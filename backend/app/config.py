from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings come from environment variables or the .env file."""

    app_env: str = "local"
    llm_provider: str = "ollama"
    llm_model: str = "llama3.1"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
