"""Shared route dependencies: app settings and the current workspace."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Request
from qdrant_client import QdrantClient

from app.config import Settings
from app.config import settings as default_settings
from app.rag.embeddings import EmbeddingProvider, get_embedding_provider
from app.rag.vector_store import VectorStore


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def get_workspace_id(settings: SettingsDep) -> str:
    """Until login exists, everyone shares one workspace. Login will replace this."""
    return settings.default_workspace_id


WorkspaceId = Annotated[str, Depends(get_workspace_id)]


@lru_cache
def get_embedder() -> EmbeddingProvider:
    """One embedding model shared by all requests. Tests replace this."""
    return get_embedding_provider()


@lru_cache
def get_vector_store() -> VectorStore:
    """One Qdrant connection shared by all requests. Tests replace this."""
    return VectorStore(QdrantClient(url=default_settings.qdrant_url, timeout=15))


EmbedderDep = Annotated[EmbeddingProvider, Depends(get_embedder)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
