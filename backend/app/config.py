from pathlib import Path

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
