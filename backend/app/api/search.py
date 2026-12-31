"""Search: find the chunks whose meaning is closest to a question."""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import EmbedderDep, VectorStoreDep, WorkspaceId
from app.db.models import Chunk, Document
from app.db.session import DbSession

logger = logging.getLogger(__name__)
router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: Annotated[str, Field(min_length=1, max_length=500)]
    top_k: Annotated[int, Field(ge=1, le=20)] = 5
    document_id: uuid.UUID | None = None  # search inside one document only


class SearchResult(BaseModel):
    score: float
    chunk_id: int
    chunk_index: int
    page_number: int
    document_id: uuid.UUID
    filename: str
    text: str


class SearchResponse(BaseModel):
    query: str
    embedding_model: str
    results: list[SearchResult]


@router.post("/search", response_model=SearchResponse)
def search(
    body: SearchRequest,
    db: DbSession,
    workspace_id: WorkspaceId,
    embedder: EmbedderDep,
    store: VectorStoreDep,
) -> SearchResponse:
    """Vector search over everything that has been indexed in this workspace."""
    vector = embedder.embed_query(body.query)
    hits = store.search(
        embedder.model,
        vector,
        workspace_id,
        limit=body.top_k,
        document_id=str(body.document_id) if body.document_id else None,
    )

    # Qdrant only knows ids and scores. The text and filenames come from Postgres.
    rows = db.execute(
        select(Chunk, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.id.in_([hit.chunk_id for hit in hits]), Chunk.workspace_id == workspace_id)
    ).all()
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}

    results = [
        SearchResult(
            score=hit.score,
            chunk_id=hit.chunk_id,
            chunk_index=by_id[hit.chunk_id][0].chunk_index,
            page_number=by_id[hit.chunk_id][0].page_number,
            document_id=by_id[hit.chunk_id][0].document_id,
            filename=by_id[hit.chunk_id][1],
            text=by_id[hit.chunk_id][0].text,
        )
        for hit in hits
        if hit.chunk_id in by_id  # skip anything that no longer exists in Postgres
    ]
    logger.info(
        "search done",
        extra={"query_chars": len(body.query), "results": len(results), "top_k": body.top_k},
    )
    return SearchResponse(query=body.query, embedding_model=embedder.model, results=results)
