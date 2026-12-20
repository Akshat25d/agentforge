from fastapi import FastAPI

from app.config import settings

app = FastAPI(title="AgentForge", version="0.1.0")


@app.get("/health")
def health() -> dict:
    """Simple check that the service is alive."""
    return {"status": "ok", "env": settings.app_env}
