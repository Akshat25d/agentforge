"""Builds the model provider from settings.

Change LLM_PROVIDER in .env to switch the main model.
Set LLM_FALLBACK_PROVIDERS (for example "gemini,ollama") to add automatic backups.
"""

import logging

from app.config import Settings
from app.config import settings as default_settings
from app.models.base import LLMError, LLMProvider
from app.models.fake import FakeProvider
from app.models.gemini import GeminiProvider
from app.models.groq import GroqProvider
from app.models.ollama import OllamaProvider
from app.models.resilience import FallbackProvider, RetryingProvider

logger = logging.getLogger(__name__)


def _model_name(name: str, s: Settings, primary: bool) -> str:
    """The main provider can use LLM_MODEL. Everyone else uses their own *_MODEL setting."""
    if primary and s.llm_model:
        return s.llm_model
    model = {
        "ollama": s.ollama_model,
        "groq": s.groq_model,
        "gemini": s.gemini_model,
    }.get(name, "")
    if not model:
        hint = "LLM_MODEL or " if primary else ""
        raise LLMError(f"No model name set for {name}. Set {hint}{name.upper()}_MODEL in .env.")
    return model


def build_single(name: str, s: Settings, primary: bool = True) -> LLMProvider:
    """Build one plain provider (no retry or fallback wrapping)."""
    if name == "fake":
        return FakeProvider(model=s.llm_model or "fake-model")

    model = _model_name(name, s, primary)
    if name == "ollama":
        return OllamaProvider(model, base_url=s.ollama_base_url, timeout=s.llm_timeout_seconds)
    if name == "groq":
        return GroqProvider(model, api_key=s.groq_api_key, timeout=s.llm_timeout_seconds)
    if name == "gemini":
        return GeminiProvider(model, api_key=s.gemini_api_key, timeout=s.llm_timeout_seconds)
    raise LLMError(f"Unknown provider '{name}'. Use: fake, ollama, groq or gemini.")


def _provider_names(s: Settings) -> list[str]:
    names = [s.llm_provider, *s.llm_fallback_providers.split(",")]
    cleaned = [n.strip().lower() for n in names if n.strip()]
    return list(dict.fromkeys(cleaned))  # remove duplicates, keep order


def get_provider(settings: Settings | None = None) -> LLMProvider:
    s = settings or default_settings
    names = _provider_names(s)
    if not names:
        raise LLMError("LLM_PROVIDER is empty. Set it in .env.")

    providers: list[LLMProvider] = []
    for index, name in enumerate(names):
        try:
            provider = build_single(name, s, primary=(index == 0))
        except LLMError as error:
            if index == 0:
                raise  # the main provider must work
            logger.warning("Skipping backup provider %s: %s", name, error)
            continue
        if name != "fake":
            provider = RetryingProvider(
                provider,
                max_retries=s.llm_max_retries,
                base_delay=s.llm_retry_base_delay,
            )
        providers.append(provider)

    return providers[0] if len(providers) == 1 else FallbackProvider(providers)
