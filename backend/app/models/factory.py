"""Picks the right provider from settings. Change LLM_PROVIDER in .env to switch."""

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
