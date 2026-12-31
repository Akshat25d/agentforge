"""Qdrant wrapper. Postgres is the source of truth; this index can always be rebuilt.

One collection per embedding model, because numbers from different models cannot be compared.
Each point is one chunk. Its id is the chunk's database id, and it carries only small
metadata (workspace, document, page). The chunk text stays in Postgres.
"""

import logging
import re
import warnings
from dataclasses import dataclass
from functools import wraps

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.errors import AppError

logger = logging.getLogger(__name__)

COLLECTION_PREFIX = "chunks_"


@dataclass(frozen=True)
class VectorPoint:
    chunk_id: int
    vector: list[float]
    page_number: int
    chunk_index: int


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    score: float


def collection_name(model: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")[:60]
    return COLLECTION_PREFIX + slug


def _guarded(method):
    """Turn any Qdrant failure into one safe API error. The details go to the log."""

    @wraps(method)
    def wrapper(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except AppError:
            raise
        except Exception as error:
            logger.error("vector store call failed: %s", error)
            raise AppError(
                503,
                "search_index_unavailable",
                "The search index is not reachable right now. Please try again later.",
            ) from error

    return wrapper


def _filter(workspace_id: str | None = None, document_id: str | None = None) -> Filter:
    must = []
    if workspace_id is not None:
        must.append(FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id)))
    if document_id is not None:
        must.append(FieldCondition(key="document_id", match=MatchValue(value=document_id)))
    return Filter(must=must)


class VectorStore:
    def __init__(self, client: QdrantClient) -> None:
        self._client = client

    @_guarded
    def collection_exists(self, model: str) -> bool:
        return self._client.collection_exists(collection_name(model))

    @_guarded
    def ensure_collection(self, model: str, dimension: int) -> None:
        name = collection_name(model)
        if self._client.collection_exists(name):
            existing = self._client.get_collection(name).config.params.vectors.size
            if existing != dimension:
                raise AppError(
                    500,
                    "embedding_dimension_mismatch",
                    f"The search index for this model stores {existing} numbers per vector, "
                    f"not {dimension}.",
                )
            return
        self._client.create_collection(
            name, vectors_config=VectorParams(size=dimension, distance=Distance.COSINE)
        )
        with warnings.catch_warnings():  # local test mode ignores indexes and warns about it
            warnings.simplefilter("ignore")
            for field in ("workspace_id", "document_id"):
                self._client.create_payload_index(name, field, PayloadSchemaType.KEYWORD)

    @_guarded
    def upsert_document(
        self,
        model: str,
        workspace_id: str,
        document_id: str,
        points: list[VectorPoint],
        batch_size: int = 128,
    ) -> None:
        """Store the new vectors first, then remove any old ones of this document."""
        name = collection_name(model)
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self._client.upsert(
                name,
                points=[
                    PointStruct(
                        id=p.chunk_id,
                        vector=p.vector,
                        payload={
                            "workspace_id": workspace_id,
                            "document_id": document_id,
                            "page_number": p.page_number,
                            "chunk_index": p.chunk_index,
                        },
                    )
                    for p in batch
                ],
            )
        stale = _filter(document_id=document_id)
        stale.must_not = [HasIdCondition(has_id=[p.chunk_id for p in points])]
        self._client.delete(name, points_selector=FilterSelector(filter=stale))

    @_guarded
    def delete_document(self, document_id: str) -> None:
        """Remove a document's vectors from every collection (one per embedding model)."""
        for collection in self._client.get_collections().collections:
            if collection.name.startswith(COLLECTION_PREFIX):
                self._client.delete(
                    collection.name,
                    points_selector=FilterSelector(filter=_filter(document_id=document_id)),
                )

    @_guarded
    def search(
        self,
        model: str,
        vector: list[float],
        workspace_id: str,
        limit: int,
        document_id: str | None = None,
    ) -> list[Hit]:
        name = collection_name(model)
        if not self._client.collection_exists(name):
            return []
        response = self._client.query_points(
            name,
            query=vector,
            query_filter=_filter(workspace_id, document_id),
            limit=limit,
        )
        return [Hit(chunk_id=int(point.id), score=float(point.score)) for point in response.points]
