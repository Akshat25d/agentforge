"""Wrappers that make any provider more reliable: retry, then fall back to a backup."""

import logging
import random
import time
from collections.abc import Callable

from app.models.base import LLMError, LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class RetryingProvider(LLMProvider):
    """Tries again after temporary errors (rate limit, timeout, server error).

    Waits 1s, 2s, 4s... between tries (the base delay doubles each time).
    Permanent errors, such as a wrong API key, are raised immediately.
    """

    def __init__(
        self,
        inner: LLMProvider,
        max_retries: int = 2,
        base_delay: float = 1.0,
        jitter: float = 0.25,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(inner.model)
        self.name = inner.name
        self._inner = inner
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._jitter = jitter
        self._sleep = sleep

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        attempt = 0
        while True:
            try:
                return self._inner.generate(prompt, system)
            except LLMError as error:
                if not error.retryable or attempt >= self._max_retries:
                    raise
                delay = self._base_delay * (2**attempt)
                delay += random.uniform(0, delay * self._jitter)  # avoids retrying in lockstep
                attempt += 1
                logger.warning(
                    "%s failed (%s). Retry %d/%d in %.1fs",
                    self.name,
                    error,
                    attempt,
                    self._max_retries,
                    delay,
                )
                self._sleep(delay)


class FallbackProvider(LLMProvider):
    """Tries providers in order and returns the first answer that works."""

    name = "fallback"

    def __init__(self, providers: list[LLMProvider]) -> None:
        if not providers:
            raise ValueError("FallbackProvider needs at least one provider")
        super().__init__(providers[0].model)
        self._providers = providers

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        failures: list[str] = []
        for provider in self._providers:
            try:
                return provider.generate(prompt, system)
            except LLMError as error:
                logger.warning("%s failed, trying the next provider: %s", provider.name, error)
                failures.append(f"{provider.name}: {error}")
        raise LLMError("All providers failed. " + " | ".join(failures))
