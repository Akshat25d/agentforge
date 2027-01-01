"""Finds the best chunks for a question: vector search + keyword search, merged, then re-ranked.

1. Vector search   - finds chunks with similar MEANING.
2. Keyword search  - finds chunks with the same WORDS (names, numbers, codes).
3. Merge (RRF)     - combines the two ranked lists without having to compare their scores.
4. Re-rank         - a slower, smarter model reorders the best few candidates.

If a helper is unavailable (vector index down, re-ranker not downloaded), the search still
answers with what it has and says so in `warnings`.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Chunk, Document
from app.errors import AppError
from app.models.base import LLMError
from app.rag.embeddings import EmbeddingProvider
from app.rag.keyword_search import KeywordIndex
from app.rag.reranking import Reranker
from app.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

Mode = Literal["hybrid", "vector", "keyword"]
RRF_K = 60  # the usual constant; it keeps one very high rank from dominating the merge


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion. An item scores 1/(k+rank) in every list it appears in."""
    scores: dict[int, float] = defaultdict(float)
    best_rank: dict[int, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], best_rank[pair[0]], pair[0]))


@dataclass
class Retrieved:
    chunk: Chunk
    filename: str
    score: float  # the score the final order is based on
    vector_score: float | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None


@dataclass
class Outcome:
    results: list[Retrieved]
    mode: str
    reranked: bool
    warnings: list[str] = field(default_factory=list)


def retrieve(
    *,
    db: Session,
    store: VectorStore,
    embedder: EmbeddingProvider,
    keyword_index: KeywordIndex,
    reranker: Reranker | None,
    settings: Settings,
    workspace_id: str,
    query: str,
    top_k: int,
    mode: Mode = "hybrid",
    rerank: bool | None = None,
    document_id: str | None = None,
) -> Outcome:
    warnings: list[str] = []
    want_rerank = settings.rerank_by_default if rerank is None else rerank
    take = max(top_k, settings.rerank_candidates) if want_rerank else top_k
    pool = max(settings.candidate_pool, take)

    vector_scores: dict[int, float] = {}
    keyword_scores: dict[int, float] = {}
    vector_order: list[int] = []
    keyword_order: list[int] = []

    if mode in ("vector", "hybrid"):
        try:
            vector = embedder.embed_query(query)
            hits = store.search(embedder.model, vector, workspace_id, pool, document_id)
            vector_order = [hit.chunk_id for hit in hits]
            vector_scores = {hit.chunk_id: hit.score for hit in hits}
        except (AppError, LLMError) as error:
            if mode == "vector":
                raise
            logger.warning("vector search unavailable, using keywords only: %s", error)
            warnings.append("Vector search was unavailable, so only keyword results are shown.")

    if mode in ("keyword", "hybrid"):
        key_hits = keyword_index.search(db, workspace_id, query, pool, document_id)
        keyword_order = [hit.chunk_id for hit in key_hits]
        keyword_scores = {hit.chunk_id: hit.score for hit in key_hits}

    if mode == "hybrid":
        merged = rrf_fuse([ranking for ranking in (vector_order, keyword_order) if ranking])
        ordered = [(chunk_id, score) for chunk_id, score in merged]
    elif mode == "vector":
        ordered = [(chunk_id, vector_scores[chunk_id]) for chunk_id in vector_order]
    else:
        ordered = [(chunk_id, keyword_scores[chunk_id]) for chunk_id in keyword_order]
    ordered = ordered[:take]

    # Search only knows ids. Text and file names come from Postgres, which also drops any
    # vector whose chunk has since been deleted.
    rows = db.execute(
        select(Chunk, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(
            Chunk.id.in_([chunk_id for chunk_id, _ in ordered]), Chunk.workspace_id == workspace_id
        )
    ).all()
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}
    results = [
        Retrieved(
            chunk=by_id[chunk_id][0],
            filename=by_id[chunk_id][1],
            score=score,
            vector_score=vector_scores.get(chunk_id),
            keyword_score=keyword_scores.get(chunk_id),
        )
        for chunk_id, score in ordered
        if chunk_id in by_id
    ]

    reranked = False
    if want_rerank and len(results) > 1:
        if reranker is None:
            warnings.append("Re-ranking was requested but no re-ranker is configured.")
        else:
            try:
                scores = reranker.rerank(query, [item.chunk.text for item in results])
                for item, score in zip(results, scores, strict=True):
                    item.rerank_score = score
                    item.score = score
                results.sort(key=lambda item: -(item.rerank_score or 0.0))  # stable for ties
                reranked = True
            except LLMError as error:
                logger.warning("re-ranking unavailable, keeping the merged order: %s", error)
                warnings.append("Re-ranking was unavailable, so the merged order is shown.")

    return Outcome(results=results[:top_k], mode=mode, reranked=reranked, warnings=warnings)
