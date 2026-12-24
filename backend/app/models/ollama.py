"""Ollama: runs open models on your own computer. Free, private, no key needed."""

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
