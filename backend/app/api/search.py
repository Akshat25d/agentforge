"""Search: find the chunks that best answer a question."""

import logging
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api.deps import (
    EmbedderDep,
    KeywordIndexDep,
    RerankerDep,
    SettingsDep,
    VectorStoreDep,
    WorkspaceId,
)
from app.db.session import DbSession
from app.rag.retrieval import retrieve

logger = logging.getLogger(__name__)
router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: Annotated[str, Field(min_length=1, max_length=500)]
    top_k: Annotated[int, Field(ge=1, le=20)] = 5
    document_id: uuid.UUID | None = None  # search inside one document only
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    rerank: bool | None = None  # None = use the server default


class SearchResult(BaseModel):
    score: float  # the score the order is based on
    vector_score: float | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None
    chunk_id: int
    chunk_index: int
    page_number: int
    document_id: uuid.UUID
    filename: str
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    reranked: bool
    embedding_model: str
    warnings: list[str] = []
    results: list[SearchResult]


@router.post("/search", response_model=SearchResponse)
def search(
    body: SearchRequest,
    db: DbSession,
    workspace_id: WorkspaceId,
    settings: SettingsDep,
    embedder: EmbedderDep,
    store: VectorStoreDep,
    keyword_index: KeywordIndexDep,
    reranker: RerankerDep,
) -> SearchResponse:
    """Hybrid search: meaning (vectors) plus exact words (keywords), then re-ranking."""
    outcome = retrieve(
        db=db,
        store=store,
        embedder=embedder,
        keyword_index=keyword_index,
        reranker=reranker,
        settings=settings,
        workspace_id=workspace_id,
        query=body.query,
        top_k=body.top_k,
        mode=body.mode,
        rerank=body.rerank,
        document_id=str(body.document_id) if body.document_id else None,
    )
    logger.info(
        "search done",
        extra={
            "query_chars": len(body.query),
            "mode": outcome.mode,
            "reranked": outcome.reranked,
            "results": len(outcome.results),
            "warnings": len(outcome.warnings),
        },
    )
    return SearchResponse(
        query=body.query,
        mode=outcome.mode,
        reranked=outcome.reranked,
        embedding_model=embedder.model,
        warnings=outcome.warnings,
        results=[
            SearchResult(
                score=item.score,
                vector_score=item.vector_score,
                keyword_score=item.keyword_score,
                rerank_score=item.rerank_score,
                chunk_id=item.chunk.id,
                chunk_index=item.chunk.chunk_index,
                page_number=item.chunk.page_number,
                document_id=item.chunk.document_id,
                filename=item.filename,
                text=item.chunk.text,
            )
            for item in outcome.results
        ],
    )
