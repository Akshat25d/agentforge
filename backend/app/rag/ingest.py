"""Stores chunks for a document. Safe to run again: old chunks are replaced."""

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.rag.chunking import build_chunks


def replace_chunks(
    db: Session,
    document: Document,
    page_texts: list[str],
    size: int,
    overlap: int,
) -> int:
    """Delete the document's chunks and create new ones. The caller commits."""
    pieces = build_chunks(page_texts, size, overlap)
    db.execute(delete(Chunk).where(Chunk.document_id == document.id))
    db.add_all(
        Chunk(
            document_id=document.id,
            workspace_id=document.workspace_id,
            chunk_index=piece.chunk_index,
            page_number=piece.page_number,
            text=piece.text,
            char_count=len(piece.text),
        )
        for piece in pieces
    )
    document.chunk_count = len(pieces)
    document.status = "chunked"
    document.embedding_model = None  # old vectors no longer match these chunks
    return len(pieces)
