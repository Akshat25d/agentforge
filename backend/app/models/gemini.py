"""Gemini: Google's hosted models, with a free tier. Needs an API key."""

import time

import httpx

from app.models.base import LLMError, LLMProvider, LLMResponse, elapsed_ms, post_json

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(model)
        if not api_key:
            raise LLMError("GEMINI_API_KEY is empty. Add it to your .env file.")
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        model_path = self.model.removeprefix("models/")
        url = f"{GEMINI_BASE_URL}/models/{model_path}:generateContent"
        payload: dict = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if system:
            payload["system_instruction"] = {"parts": [{"text": system}]}
        headers = {"x-goog-api-key": self._api_key}

        start = time.perf_counter()
        data = post_json(self._client, url, payload, headers)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise LLMError(f"Unexpected Gemini reply: {str(data)[:200]}") from error
        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
            latency_ms=elapsed_ms(start),
        )
