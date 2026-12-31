"""Embeds a document's chunks and stores the vectors. Safe to run again."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.errors import AppError
from app.rag.embeddings import EmbeddingProvider
from app.rag.vector_store import VectorPoint, VectorStore


def index_document(
    db: Session,
    store: VectorStore,
    embedder: EmbeddingProvider,
    document: Document,
) -> int:
    """Embed every chunk of the document and replace its vectors. The caller commits."""
    chunks = list(
        db.scalars(
            select(Chunk)
            .where(Chunk.document_id == document.id, Chunk.workspace_id == document.workspace_id)
            .order_by(Chunk.chunk_index)
        )
    )
    if not chunks:
        raise AppError(
            409, "document_not_chunked", "This document has no chunks yet. Run rechunk first."
        )

    # Slow step first. If it fails, nothing has changed anywhere.
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])

    store.ensure_collection(embedder.model, embedder.dimension)
    store.upsert_document(
        embedder.model,
        workspace_id=document.workspace_id,
        document_id=str(document.id),
        points=[
            VectorPoint(chunk.id, vector, chunk.page_number, chunk.chunk_index)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    )
    document.status = "indexed"
    document.embedding_model = embedder.model
    return len(chunks)
