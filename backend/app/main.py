from fastapi import FastAPI

from app.api import documents, llm, search
from app.config import Settings
from app.config import settings as default_settings
from app.errors import register_error_handlers
from app.logging_config import setup_logging
from app.middleware import register_middleware


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or default_settings
    setup_logging(
        s.log_level,
        s.log_json,
        secrets=[s.groq_api_key, s.gemini_api_key, s.jwt_secret],
    )

    app = FastAPI(title="AgentForge", version="0.1.0")
    app.state.settings = s  # routes read their limits from here (see api/deps.py)
    register_middleware(app)
    register_error_handlers(app)

    app.include_router(documents.router)
    app.include_router(search.router)

    # Diagnostic routes cost model quota, so they are off in production until we add login.
    if s.app_env != "production":
        app.include_router(llm.router)

    @app.get("/health")
    def health() -> dict:
        """Simple check that the service is alive."""
        return {"status": "ok", "env": s.app_env}

    return app


app = create_app()
