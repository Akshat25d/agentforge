import json

import httpx
import pytest

from app.config import Settings
from app.models.base import LLMError, post_json
from app.models.factory import get_provider
from app.models.fake import FakeProvider
from app.models.gemini import GeminiProvider
from app.models.groq import GroqProvider
from app.models.ollama import OllamaProvider


def make_client(handler) -> httpx.Client:
    """An HTTP client that never touches the internet; `handler` plays the server."""
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fake_provider_returns_reply_and_records_prompt():
    provider = FakeProvider(reply="hello")
    result = provider.generate("hi there")
    assert result.text == "hello"
    assert provider.prompts == ["hi there"]


def test_ollama_parses_reply_and_sends_system_message():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is False
        assert body["messages"][0] == {"role": "system", "content": "Be brief."}
        assert body["messages"][-1] == {"role": "user", "content": "hi"}
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "hello"},
                "prompt_eval_count": 5,
                "eval_count": 7,
            },
        )

    provider = OllamaProvider("llama3.1", client=make_client(handler))
    result = provider.generate("hi", system="Be brief.")
    assert result.text == "hello"
    assert result.provider == "ollama"
    assert (result.input_tokens, result.output_tokens) == (5, 7)


def test_ollama_server_error_becomes_llm_error():
    provider = OllamaProvider(
        "llama3.1", client=make_client(lambda request: httpx.Response(500, text="boom"))
    )
    with pytest.raises(LLMError):
        provider.generate("hi")


def test_ollama_bad_reply_shape_becomes_llm_error():
    provider = OllamaProvider(
        "llama3.1", client=make_client(lambda request: httpx.Response(200, json={"oops": 1}))
    )
    with pytest.raises(LLMError):
        provider.generate("hi")


def test_groq_sends_key_and_parses_reply():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "hey"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    provider = GroqProvider("some-model", api_key="test-key", client=make_client(handler))
    result = provider.generate("hi")
    assert result.text == "hey"
    assert (result.input_tokens, result.output_tokens) == (3, 2)


def test_groq_without_key_fails_clearly():
    with pytest.raises(LLMError):
        GroqProvider("some-model", api_key="")


def test_gemini_sends_key_system_instruction_and_parses_reply():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models/gem-model:generateContent")
        assert request.headers["x-goog-api-key"] == "test-key"
        body = json.loads(request.content)
        assert body["system_instruction"]["parts"][0]["text"] == "Be brief."
        assert body["contents"][0]["parts"][0]["text"] == "hi"
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "hel"}, {"text": "lo"}]}}],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 6},
            },
        )

    provider = GeminiProvider("models/gem-model", api_key="test-key", client=make_client(handler))
    result = provider.generate("hi", system="Be brief.")
    assert result.text == "hello"
    assert (result.input_tokens, result.output_tokens) == (4, 6)


def test_gemini_blocked_reply_becomes_llm_error():
    reply = {"promptFeedback": {"blockReason": "SAFETY"}}
    provider = GeminiProvider(
        "gem-model",
        api_key="k",
        client=make_client(lambda request: httpx.Response(200, json=reply)),
    )
    with pytest.raises(LLMError):
        provider.generate("hi")


def test_gemini_without_key_fails_clearly():
    with pytest.raises(LLMError):
        GeminiProvider("gem-model", api_key="")


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(429, True), (500, True), (503, True), (408, True), (401, False), (404, False)],
)
def test_error_status_marks_retryable_correctly(status, retryable):
    client = make_client(lambda request: httpx.Response(status, text="x"))
    with pytest.raises(LLMError) as info:
        post_json(client, "http://test", {})
    assert info.value.retryable is retryable


def test_network_failure_is_retryable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no connection")

    with pytest.raises(LLMError) as info:
        post_json(make_client(handler), "http://test", {})
    assert info.value.retryable is True


def test_factory_picks_provider_from_settings():
    assert isinstance(get_provider(Settings(_env_file=None, llm_provider="fake")), FakeProvider)
    ollama = get_provider(Settings(_env_file=None, llm_provider="ollama"))
    assert ollama.name == "ollama"
    groq = get_provider(
        Settings(_env_file=None, llm_provider="groq", groq_api_key="k", llm_model="m")
    )
    assert groq.name == "groq"
    gemini = get_provider(
        Settings(_env_file=None, llm_provider="gemini", gemini_api_key="k", gemini_model="m")
    )
    assert gemini.name == "gemini"


def test_factory_rejects_unknown_provider():
    with pytest.raises(LLMError):
        get_provider(Settings(_env_file=None, llm_provider="nope"))


def test_factory_main_provider_without_model_fails_clearly():
    with pytest.raises(LLMError, match="GROQ_MODEL"):
        get_provider(Settings(_env_file=None, llm_provider="groq", groq_api_key="k"))


def test_factory_builds_fallback_chain_with_each_providers_own_model():
    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_model="main-model",
        groq_api_key="k",
        llm_fallback_providers="gemini, ollama",
        gemini_api_key="k",
        gemini_model="gem-model",
    )
    provider = get_provider(settings)
    assert provider.name == "fallback"
    assert [(p.name, p.model) for p in provider._providers] == [
        ("groq", "main-model"),
        ("gemini", "gem-model"),
        ("ollama", "llama3.1"),
    ]


def test_factory_skips_backup_that_cannot_be_built():
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        llm_fallback_providers="gemini",  # no key, so it is skipped
    )
    assert get_provider(settings).name == "ollama"
