"""Common building blocks for talking to language models."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx


class LLMError(Exception):
    """Raised when a model call fails (network, bad key, bad reply).

    `retryable` is True for temporary problems (timeouts, rate limits, server errors)
    where trying again a moment later may work. It is False for permanent ones
    (wrong key, wrong model name, bad request) where retrying is pointless.
    """

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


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


def is_retryable_status(status_code: int) -> bool:
    """Timeouts, rate limits and server errors are temporary. Other 4xx errors are not."""
    return status_code in (408, 429) or status_code >= 500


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
        raise LLMError(f"Could not reach the model server: {error}", retryable=True) from error

    if response.status_code >= 400:
        raise LLMError(
            f"Model server returned {response.status_code}: {response.text[:200]}",
            retryable=is_retryable_status(response.status_code),
        )

    try:
        return response.json()
    except ValueError as error:
        raise LLMError("Model server did not return valid JSON") from error
