"""Groq: fast hosted open models with a free tier. Needs an API key."""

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
