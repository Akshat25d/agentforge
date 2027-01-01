import sys
import types

import pytest

from app.config import Settings
from app.models.base import LLMError
from app.rag.reranking import FakeReranker, FastEmbedReranker, get_reranker


def test_fake_reranker_scores_by_shared_words():
    scores = FakeReranker().rerank(
        "factory reset router",
        ["reset the router to factory settings", "warranty lasts 24 months", "reset the modem"],
    )
    assert scores[0] > scores[2] > scores[1]


def test_fake_reranker_with_nothing_to_match_scores_zero():
    assert FakeReranker().rerank("the and", ["anything"]) == [0.0]


class StubCrossEncoder:
    created: list[tuple[str, str | None]] = []
    fail = False

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        if StubCrossEncoder.fail:
            raise RuntimeError("no internet")
        StubCrossEncoder.created.append((model_name, cache_dir))

    def rerank(self, query, documents):
        return (float(len(document)) for document in documents)


@pytest.fixture
def stub_library(monkeypatch):
    StubCrossEncoder.created, StubCrossEncoder.fail = [], False
    fastembed = types.ModuleType("fastembed")
    rerank = types.ModuleType("fastembed.rerank")
    cross = types.ModuleType("fastembed.rerank.cross_encoder")
    cross.TextCrossEncoder = StubCrossEncoder
    monkeypatch.setitem(sys.modules, "fastembed", fastembed)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", rerank)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", cross)
    return StubCrossEncoder


def test_fastembed_reranker_returns_one_score_per_text_and_loads_once(stub_library):
    reranker = FastEmbedReranker("stub/reranker", cache_dir="cache-folder")
    assert reranker.rerank("q", ["a", "bbb"]) == [1.0, 3.0]
    assert reranker.rerank("q", ["cc"]) == [2.0]
    assert stub_library.created == [("stub/reranker", "cache-folder")]


def test_fastembed_reranker_load_failure_mentions_the_download(stub_library):
    stub_library.fail = True
    with pytest.raises(LLMError, match="internet download"):
        FastEmbedReranker("stub/reranker").rerank("q", ["a"])


def test_fastembed_reranker_missing_library_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", None)
    with pytest.raises(LLMError, match="pip install fastembed"):
        FastEmbedReranker("stub/reranker").rerank("q", ["a"])


def test_factory_choices():
    assert get_reranker(Settings(_env_file=None, reranker_provider="none")) is None
    assert get_reranker(Settings(_env_file=None, reranker_provider="fake")).name == "fake"
    fast = get_reranker(Settings(_env_file=None, reranker_provider="fastembed"))
    assert fast.model == "Xenova/ms-marco-MiniLM-L-6-v2"
    chosen = Settings(_env_file=None, reranker_provider="fastembed", reranker_model="x/y")
    assert get_reranker(chosen).model == "x/y"
    with pytest.raises(LLMError):
        get_reranker(Settings(_env_file=None, reranker_provider="nope"))
