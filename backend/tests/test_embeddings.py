import json
import math
import sys
import types

import httpx
import pytest

from app.config import Settings
from app.models.base import LLMError
from app.rag.embeddings import (
    FakeEmbeddingProvider,
    FastEmbedProvider,
    OllamaEmbeddingProvider,
    get_embedding_provider,
)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # vectors are already length 1


# ---------------------------------------------------------------- fake


def test_fake_embeddings_are_repeatable_and_normalised():
    provider = FakeEmbeddingProvider()
    first = provider.embed_documents(["factory reset the router"])[0]
    second = provider.embed_query("factory reset the router")
    assert first == second
    assert len(first) == provider.dimension == 256
    assert math.isclose(sum(x * x for x in first), 1.0, rel_tol=1e-9)


def test_fake_embeddings_put_similar_texts_closer():
    provider = FakeEmbeddingProvider()
    question, related, unrelated = provider.embed_documents(
        [
            "how do I factory reset the router",
            "hold the reset button to factory reset the router",
            "banana bread needs ripe bananas",
        ]
    )
    assert cosine(question, related) > cosine(question, unrelated)


# ------------------------------------------------------------ fastembed (stand-in library)


class StubTextEmbedding:
    created: list[tuple[str, str | None]] = []
    batches: list[tuple[str, int]] = []
    fail = False

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        if StubTextEmbedding.fail:
            raise RuntimeError("no internet")
        StubTextEmbedding.created.append((model_name, cache_dir))

    @staticmethod
    def list_supported_models():
        return [{"model": "stub/model", "dim": 3}]

    def passage_embed(self, texts):
        StubTextEmbedding.batches.append(("passage", len(texts)))
        return ([float(len(text)), 0.0, 1.0] for text in texts)

    def query_embed(self, text):
        StubTextEmbedding.batches.append(("query", len(text)))
        return iter([[9.0, 9.0, 9.0]])


@pytest.fixture
def stub_fastembed(monkeypatch):
    StubTextEmbedding.created, StubTextEmbedding.batches, StubTextEmbedding.fail = [], [], False
    module = types.ModuleType("fastembed")
    module.TextEmbedding = StubTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return StubTextEmbedding


def test_fastembed_reports_dimension_without_loading_the_model(stub_fastembed):
    provider = FastEmbedProvider("stub/model")
    assert provider.dimension == 3
    assert stub_fastembed.created == []


def test_fastembed_unknown_model_gives_clear_error(stub_fastembed):
    with pytest.raises(LLMError, match="does not support"):
        _ = FastEmbedProvider("not/a-model").dimension


def test_fastembed_embeds_documents_in_batches(stub_fastembed):
    provider = FastEmbedProvider("stub/model", batch_size=2, cache_dir="cache-folder")
    vectors = provider.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert stub_fastembed.batches == [("passage", 2), ("passage", 2), ("passage", 1)]
    assert stub_fastembed.created == [("stub/model", "cache-folder")]  # loaded once


def test_fastembed_uses_query_mode_for_questions(stub_fastembed):
    provider = FastEmbedProvider("stub/model")
    assert provider.embed_query("what is it") == [9.0, 9.0, 9.0]
    assert stub_fastembed.batches == [("query", 1)]  # one question, sent as a list of one


def test_fastembed_load_failure_mentions_the_download(stub_fastembed):
    stub_fastembed.fail = True
    with pytest.raises(LLMError, match="internet download"):
        FastEmbedProvider("stub/model").embed_documents(["x"])


def test_fastembed_missing_library_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(LLMError, match="pip install fastembed"):
        FastEmbedProvider("stub/model").embed_documents(["x"])


# ---------------------------------------------------------------- ollama


def make_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_embeds_with_prefixes_for_nomic_models():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload["input"])
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2] for _ in payload["input"]]})

    provider = OllamaEmbeddingProvider("nomic-embed-text", client=make_client(handler))
    provider.embed_documents(["first", "second"])
    provider.embed_query("question")
    assert seen[0] == ["search_document: first", "search_document: second"]
    assert seen[1] == ["search_query: question"]


def test_ollama_dimension_is_found_by_probing():
    provider = OllamaEmbeddingProvider(
        "other-model",
        client=make_client(lambda r: httpx.Response(200, json={"embeddings": [[1.0] * 5]})),
    )
    assert provider.dimension == 5


def test_ollama_wrong_number_of_embeddings_is_an_error():
    provider = OllamaEmbeddingProvider(
        "other-model",
        client=make_client(lambda r: httpx.Response(200, json={"embeddings": [[1.0]]})),
    )
    with pytest.raises(LLMError):
        provider.embed_documents(["a", "b"])


def test_ollama_server_problems_become_llm_errors():
    provider = OllamaEmbeddingProvider(
        "other-model", client=make_client(lambda r: httpx.Response(404, text="model not found"))
    )
    with pytest.raises(LLMError):
        provider.embed_query("x")


# ---------------------------------------------------------------- factory


def test_factory_uses_default_model_per_provider():
    assert get_embedding_provider(Settings(_env_file=None, embedding_provider="fake")).model == (
        "fake-hash-256"
    )
    fast = get_embedding_provider(Settings(_env_file=None, embedding_provider="fastembed"))
    assert fast.model == "BAAI/bge-small-en-v1.5"
    ollama = get_embedding_provider(Settings(_env_file=None, embedding_provider="ollama"))
    assert ollama.model == "nomic-embed-text"


def test_factory_respects_a_chosen_model_and_rejects_unknown_providers():
    chosen = Settings(_env_file=None, embedding_provider="fastembed", embedding_model="x/y")
    assert get_embedding_provider(chosen).model == "x/y"
    with pytest.raises(LLMError):
        get_embedding_provider(Settings(_env_file=None, embedding_provider="nope"))


def test_fastembed_cache_defaults_to_the_project_data_folder():
    provider = get_embedding_provider(Settings(_env_file=None, embedding_provider="fastembed"))
    assert provider._cache_dir.replace("\\", "/").endswith("data/models")
