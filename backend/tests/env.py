"""A ready-made test app: its own empty database, an in-memory Qdrant and a fake embedder."""

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.deps import get_embedder, get_vector_store
from app.config import Settings
from app.db.base import Base
from app.db.session import get_db
from app.main import create_app
from app.rag.embeddings import FakeEmbeddingProvider
from app.rag.vector_store import VectorStore


class Env:
    """A test app with its own empty database and search index. No Docker needed."""

    def __init__(self, store: VectorStore | None = None, **settings_overrides) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,  # one shared in-memory database for all threads
        )
        Base.metadata.create_all(self.engine)
        self.embedder = FakeEmbeddingProvider()
        self.store = store or VectorStore(QdrantClient(":memory:"))
        self.app = create_app(Settings(_env_file=None, **settings_overrides))
        self.app.dependency_overrides[get_db] = self._session
        self.app.dependency_overrides[get_embedder] = lambda: self.embedder
        self.app.dependency_overrides[get_vector_store] = lambda: self.store
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def _session(self):
        with Session(self.engine) as session:
            yield session

    def upload(self, data: bytes, filename: str = "test.pdf"):
        return self.client.post("/documents", files={"file": (filename, data, "application/pdf")})

    def count(self, model) -> int:
        with Session(self.engine) as session:
            return session.scalar(select(func.count()).select_from(model))
