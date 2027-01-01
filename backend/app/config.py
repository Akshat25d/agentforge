from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# .env lives in the project root, so it is found no matter where you run from.
ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All settings come from environment variables or the .env file."""

    app_env: str = "local"

    # Main model: fake | ollama | groq | gemini
    llm_provider: str = "ollama"
    # Model name for the MAIN provider. If empty, the provider's own *_MODEL below is used.
    llm_model: str = ""
    # Backups, tried in order if the main one fails. Example: "gemini,ollama"
    llm_fallback_providers: str = ""

    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 2  # extra tries after the first one, for temporary errors
    llm_retry_base_delay: float = 1.0  # seconds; doubles after each failed try

    # Each provider has its own model name, so a backup provider can use the right one.
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    groq_api_key: str = ""
    groq_model: str = ""
    gemini_api_key: str = ""
    gemini_model: str = ""

    # Vector search. The embedding model turns text into numbers; Qdrant stores and searches them.
    qdrant_url: str = "http://localhost:6333"
    embedding_provider: str = "fastembed"  # fastembed | ollama | fake
    embedding_model: str = ""  # empty = a sensible default for the chosen provider
    embedding_batch_size: int = 32
    embedding_cache_dir: str = ""  # empty = data/models in the project folder

    # Search behaviour
    candidate_pool: int = 30  # how many candidates each search method hands to the merge step
    rerank_candidates: int = 20  # how many merged candidates the re-ranker reads
    reranker_provider: str = "fastembed"  # fastembed | fake | none
    reranker_model: str = ""  # empty = a sensible default for the chosen provider
    rerank_by_default: bool = True

    # Database (Postgres in Docker; see .env.example for the local URL)
    database_url: str = ""

    # Document upload limits
    max_upload_bytes: int = 20 * 1024 * 1024  # 20 MB
    max_pdf_pages: int = 500
    # How documents are split for search. Sizes are in characters (about 4 per word piece).
    chunk_size: int = 800
    chunk_overlap: int = 150
    # Until login exists, everything belongs to one workspace. Every query still filters by it.
    default_workspace_id: str = "default"

    # Logging: set LOG_JSON=true in production so logs can be searched by tools.
    log_level: str = "INFO"
    log_json: bool = False

    jwt_secret: str = ""  # used later for login; declared now so it can be hidden in logs

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")


settings = Settings()
