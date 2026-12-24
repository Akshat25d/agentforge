import json

import httpx
import pytest

from app.config import Settings
from app.models.base import LLMError
from app.models.factory import get_provider
from app.models.fake import FakeProvider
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


def test_factory_picks_provider_from_settings():
    assert isinstance(get_provider(Settings(_env_file=None, llm_provider="fake")), FakeProvider)
    assert isinstance(get_provider(Settings(_env_file=None, llm_provider="ollama")), OllamaProvider)
    groq = get_provider(Settings(_env_file=None, llm_provider="groq", groq_api_key="k"))
    assert isinstance(groq, GroqProvider)


def test_factory_rejects_unknown_provider():
    with pytest.raises(LLMError):
        get_provider(Settings(_env_file=None, llm_provider="nope"))
