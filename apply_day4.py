"""
apply_day4.py - adds the model adapter (Day 4) to your AgentForge project.

Run it from the PROJECT ROOT (the folder that contains backend/ and scripts/):
    python apply_day4.py

It creates the new files and replaces backend/app/config.py with the new version.
Existing files that will be replaced are saved as <name>.bak first.
"""

from pathlib import Path

ROOT = Path.cwd()

FILES = {
    "backend/app/config.py": r'''from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# .env lives in the project root, so it is found no matter where you run from.
ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All settings come from environment variables or the .env file."""

    app_env: str = "local"

    # Which model to use: fake | ollama | groq
    llm_provider: str = "ollama"
    llm_model: str = "llama3.1"
    llm_timeout_seconds: float = 120.0

    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: str = ""

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")


settings = Settings()
''',
    "backend/app/models/base.py": r'''"""Common building blocks for talking to language models."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx


class LLMError(Exception):
    """Raised when a model call fails (network, bad key, bad reply)."""


@dataclass(frozen=True)
class LLMResponse:
    """What every provider returns, so the rest of the app never cares which one it was."""

    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0


class LLMProvider(ABC):
    """The one interface the whole platform uses to call a model."""

    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        """Send a prompt (and optional system instruction) and return the reply."""


def build_messages(prompt: str, system: str | None = None) -> list[dict[str, str]]:
    """Chat format used by Ollama and Groq."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def post_json(
    client: httpx.Client,
    url: str,
    payload: dict,
    headers: dict[str, str] | None = None,
) -> dict:
    """POST JSON and return the JSON reply. Any problem becomes an LLMError."""
    try:
        response = client.post(url, json=payload, headers=headers)
    except httpx.HTTPError as error:
        raise LLMError(f"Could not reach the model server: {error}") from error

    if response.status_code >= 400:
        raise LLMError(f"Model server returned {response.status_code}: {response.text[:200]}")

    try:
        return response.json()
    except ValueError as error:
        raise LLMError("Model server did not return valid JSON") from error
''',
    "backend/app/models/fake.py": r'''"""A fake model for tests: no network, no cost, always the same answer."""

from app.models.base import LLMProvider, LLMResponse


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, model: str = "fake-model", reply: str = "This is a fake reply.") -> None:
        super().__init__(model)
        self.reply = reply
        self.prompts: list[str] = []  # lets tests check what was sent

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=self.reply, provider=self.name, model=self.model)
''',
    "backend/app/models/ollama.py": r'''"""Ollama: runs open models on your own computer. Free, private, no key needed."""

import time

import httpx

from app.models.base import (
    LLMError,
    LLMProvider,
    LLMResponse,
    build_messages,
    elapsed_ms,
    post_json,
)


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(model)
        self._url = base_url.rstrip("/") + "/api/chat"
        self._client = client or httpx.Client(timeout=timeout)

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": build_messages(prompt, system),
            "stream": False,
        }
        start = time.perf_counter()
        data = post_json(self._client, self._url, payload)
        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as error:
            raise LLMError(f"Unexpected Ollama reply: {str(data)[:200]}") from error
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            latency_ms=elapsed_ms(start),
        )
''',
    "backend/app/models/groq.py": r'''"""Groq: fast hosted open models with a free tier. Needs an API key."""

import time

import httpx

from app.models.base import (
    LLMError,
    LLMProvider,
    LLMResponse,
    build_messages,
    elapsed_ms,
    post_json,
)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(model)
        if not api_key:
            raise LLMError("GROQ_API_KEY is empty. Add it to your .env file.")
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        payload = {"model": self.model, "messages": build_messages(prompt, system)}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        start = time.perf_counter()
        data = post_json(self._client, GROQ_URL, payload, headers)
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError(f"Unexpected Groq reply: {str(data)[:200]}") from error
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            latency_ms=elapsed_ms(start),
        )
''',
    "backend/app/models/factory.py": r'''"""Picks the right provider from settings. Change LLM_PROVIDER in .env to switch."""

from app.config import Settings
from app.config import settings as default_settings
from app.models.base import LLMError, LLMProvider
from app.models.fake import FakeProvider
from app.models.groq import GroqProvider
from app.models.ollama import OllamaProvider


def get_provider(settings: Settings | None = None) -> LLMProvider:
    s = settings or default_settings
    name = s.llm_provider.strip().lower()

    if name == "fake":
        return FakeProvider(model=s.llm_model)
    if name == "ollama":
        return OllamaProvider(
            model=s.llm_model,
            base_url=s.ollama_base_url,
            timeout=s.llm_timeout_seconds,
        )
    if name == "groq":
        return GroqProvider(
            model=s.llm_model,
            api_key=s.groq_api_key,
            timeout=s.llm_timeout_seconds,
        )
    raise LLMError(f"Unknown LLM_PROVIDER '{s.llm_provider}'. Use: fake, ollama or groq.")
''',
    "backend/tests/test_models.py": r'''import json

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
''',
    "scripts/try_llm.py": r'''"""Send one prompt to the model chosen in .env.

Run from the project root:  python scripts/try_llm.py "Explain RAG in two sentences"
"""

import sys

sys.path.insert(0, "backend")  # lets this script import the `app` package

from app.models.base import LLMError  # noqa: E402
from app.models.factory import get_provider  # noqa: E402

prompt = " ".join(sys.argv[1:]) or "Say hello in one short sentence."

try:
    provider = get_provider()
    result = provider.generate(prompt, system="You are a helpful assistant. Be brief.")
except LLMError as error:
    print(f"FAILED: {error}")
    sys.exit(1)

print(f"[{result.provider} / {result.model}]  {result.latency_ms} ms")
print(f"tokens in/out: {result.input_tokens}/{result.output_tokens}")
print()
print(result.text)
''',
}


def main() -> None:
    if not (ROOT / "backend" / "app").is_dir():
        raise SystemExit("Run this from the project root (the folder that contains backend/).")

    for rel, content in FILES.items():
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_text(encoding="utf-8") == content:
                print(f"unchanged  {rel}")
                continue
            path.with_name(path.name + ".bak").write_text(
                path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            print(f"replaced   {rel}  (old copy saved as {path.name}.bak)")
        else:
            print(f"created    {rel}")
        path.write_text(content, encoding="utf-8")

    gitignore = ROOT / ".gitignore"
    if gitignore.exists() and "*.bak" not in gitignore.read_text(encoding="utf-8"):
        with gitignore.open("a", encoding="utf-8") as handle:
            handle.write("\n# Backups made by helper scripts\n*.bak\n")
        print("updated    .gitignore (ignores *.bak)")

    print("\nDone. Next: ruff check .  and  pytest -q")


if __name__ == "__main__":
    main()
