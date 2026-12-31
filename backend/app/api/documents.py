"""Upload PDFs, list them, read their pages, delete them."""

import hashlib
import logging
import re
import uuid
from datetime import datetime
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, File, Path, Query, Response, UploadFile
from pydantic import BaseModel, ConfigDict
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import EmbedderDep, SettingsDep, VectorStoreDep, WorkspaceId
from app.db.models import Chunk, Document, Page
from app.db.session import DbSession
from app.errors import AppError
from app.rag.indexing import index_document
from app.rag.ingest import replace_chunks
from app.rag.pdf import PdfError, extract_pages

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    page_count: int
    char_count: int
    chunk_count: int
    size_bytes: int
    sha256: str
    status: str
    embedding_model: str | None = None
    created_at: datetime


class UploadOut(DocumentOut):
    duplicate: bool = False  # True if this exact file was uploaded before


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_index: int
    page_number: int
    char_count: int
    text: str


class RechunkOut(BaseModel):
    document_id: uuid.UUID
    chunk_count: int
    chunk_size: int
    chunk_overlap: int


class IndexOut(BaseModel):
    document_id: uuid.UUID
    chunk_count: int
    embedding_model: str


class IndexPendingOut(BaseModel):
    indexed: list[IndexOut]
    remaining: int  # documents still waiting. Call again if this is not 0.


class PageOut(BaseModel):
    document_id: uuid.UUID
    page_number: int
    text: str


def safe_filename(name: str | None) -> str:
    """Keep only the file name (no folders) and drop control characters."""
    base = PurePosixPath((name or "").replace("\\", "/")).name
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    return base[:255] or "document.pdf"


def _find_by_hash(db: Session, workspace_id: str, digest: str) -> Document | None:
    return db.scalar(
        select(Document).where(Document.workspace_id == workspace_id, Document.sha256 == digest)
    )


def _get_document(db: Session, workspace_id: str, document_id: uuid.UUID) -> Document:
    document = db.scalar(
        select(Document).where(Document.id == document_id, Document.workspace_id == workspace_id)
    )
    if document is None:
        raise AppError(404, "document_not_found", "Document not found.")
    return document


def _as_duplicate(document: Document) -> UploadOut:
    return UploadOut(**DocumentOut.model_validate(document).model_dump(), duplicate=True)


@router.post("", status_code=201, response_model=UploadOut)
def upload_document(
    file: Annotated[UploadFile, File()],
    db: DbSession,
    workspace_id: WorkspaceId,
    settings: SettingsDep,
    response: Response,
) -> UploadOut:
    """Upload a PDF. Its text is extracted page by page and stored."""
    limit = settings.max_upload_bytes
    data = file.file.read(limit + 1)  # read one byte too many to detect oversized files
    if len(data) > limit:
        raise AppError(
            413,
            "file_too_large",
            f"The file is too large. The limit is {limit // (1024 * 1024)} MB.",
        )
    if not data:
        raise AppError(422, "empty_file", "The uploaded file is empty.")

    digest = hashlib.sha256(data).hexdigest()
    existing = _find_by_hash(db, workspace_id, digest)
    if existing:
        response.status_code = 200
        return _as_duplicate(existing)

    try:
        texts = extract_pages(data, settings.max_pdf_pages)
    except PdfError as error:
        raise AppError(422, error.code, error.message) from error

    char_count = sum(len(text) for text in texts)
    if char_count == 0:
        raise AppError(
            422,
            "no_text_found",
            "No text could be extracted. The PDF may be a scan or contain only images.",
        )

    document = Document(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        filename=safe_filename(file.filename),
        sha256=digest,
        size_bytes=len(data),
        page_count=len(texts),
        char_count=char_count,
    )
    document.pages = [Page(page_number=n, text=text) for n, text in enumerate(texts, start=1)]
    try:
        db.add(document)
        db.flush()  # the document must exist before its chunks can point to it
        replace_chunks(db, document, texts, settings.chunk_size, settings.chunk_overlap)
        db.commit()
    except IntegrityError:
        # Two identical uploads arrived at the same moment. Return the one that won.
        db.rollback()
        existing = _find_by_hash(db, workspace_id, digest)
        if existing is None:
            raise
        response.status_code = 200
        return _as_duplicate(existing)

    db.refresh(document)
    logger.info(
        "document stored",
        extra={
            "document_id": str(document.id),
            "pages": document.page_count,
            "chunks": document.chunk_count,
            "chars": document.char_count,
            "size_bytes": document.size_bytes,
        },
    )
    return UploadOut(**DocumentOut.model_validate(document).model_dump())


@router.get("", response_model=list[DocumentOut])
def list_documents(
    db: DbSession,
    workspace_id: WorkspaceId,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Document]:
    query = (
        select(Document)
        .where(Document.workspace_id == workspace_id)
        .order_by(Document.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(query))


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, db: DbSession, workspace_id: WorkspaceId) -> Document:
    return _get_document(db, workspace_id, document_id)


@router.get("/{document_id}/pages/{page_number}", response_model=PageOut)
def get_page(
    document_id: uuid.UUID,
    page_number: Annotated[int, Path(ge=1)],
    db: DbSession,
    workspace_id: WorkspaceId,
) -> PageOut:
    document = _get_document(db, workspace_id, document_id)
    page = db.scalar(
        select(Page).where(Page.document_id == document.id, Page.page_number == page_number)
    )
    if page is None:
        raise AppError(404, "page_not_found", "Page not found.")
    return PageOut(document_id=document.id, page_number=page.page_number, text=page.text)


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
def list_chunks(
    document_id: uuid.UUID,
    db: DbSession,
    workspace_id: WorkspaceId,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Chunk]:
    """The pieces this document is split into, in reading order."""
    document = _get_document(db, workspace_id, document_id)
    query = (
        select(Chunk)
        .where(Chunk.document_id == document.id, Chunk.workspace_id == workspace_id)
        .order_by(Chunk.chunk_index)
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(query))


@router.post("/{document_id}/rechunk", response_model=RechunkOut)
def rechunk_document(
    document_id: uuid.UUID,
    db: DbSession,
    workspace_id: WorkspaceId,
    settings: SettingsDep,
    store: VectorStoreDep,
    chunk_size: Annotated[int | None, Query(ge=200, le=4000)] = None,
    chunk_overlap: Annotated[int | None, Query(ge=0, le=1000)] = None,
) -> RechunkOut:
    """Split the document again, optionally with different sizes, to compare results."""
    size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if overlap >= size:
        raise AppError(
            422, "invalid_chunk_settings", "chunk_overlap must be smaller than chunk_size."
        )

    document = _get_document(db, workspace_id, document_id)
    texts = [page.text for page in document.pages]
    store.delete_document(str(document.id))  # the old vectors point at chunks that will vanish
    count = replace_chunks(db, document, texts, size, overlap)
    db.commit()
    logger.info(
        "document rechunked",
        extra={"document_id": str(document.id), "chunks": count, "size": size, "overlap": overlap},
    )
    return RechunkOut(
        document_id=document.id, chunk_count=count, chunk_size=size, chunk_overlap=overlap
    )


@router.post("/index-pending", response_model=IndexPendingOut)
def index_pending_documents(
    db: DbSession,
    workspace_id: WorkspaceId,
    embedder: EmbedderDep,
    store: VectorStoreDep,
    batch: Annotated[int, Query(ge=1, le=20)] = 5,
) -> IndexPendingOut:
    """Index documents that are not indexed with the current embedding model yet."""
    waiting = (
        Document.workspace_id == workspace_id,
        Document.chunk_count > 0,
        or_(Document.embedding_model.is_(None), Document.embedding_model != embedder.model),
    )
    documents = list(
        db.scalars(select(Document).where(*waiting).order_by(Document.created_at).limit(batch))
    )
    done = []
    for document in documents:
        count = index_document(db, store, embedder, document)
        db.commit()
        done.append(
            IndexOut(document_id=document.id, chunk_count=count, embedding_model=embedder.model)
        )
        logger.info("document indexed", extra={"document_id": str(document.id), "chunks": count})
    remaining = len(list(db.scalars(select(Document.id).where(*waiting))))
    return IndexPendingOut(indexed=done, remaining=remaining)


@router.post("/{document_id}/index", response_model=IndexOut)
def index_one_document(
    document_id: uuid.UUID,
    db: DbSession,
    workspace_id: WorkspaceId,
    embedder: EmbedderDep,
    store: VectorStoreDep,
) -> IndexOut:
    """Create (or refresh) the search vectors for one document."""
    document = _get_document(db, workspace_id, document_id)
    count = index_document(db, store, embedder, document)
    db.commit()
    logger.info(
        "document indexed",
        extra={"document_id": str(document.id), "chunks": count, "embedding_model": embedder.model},
    )
    return IndexOut(document_id=document.id, chunk_count=count, embedding_model=embedder.model)


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: uuid.UUID,
    db: DbSession,
    workspace_id: WorkspaceId,
    store: VectorStoreDep,
) -> Response:
    document = _get_document(db, workspace_id, document_id)
    store.delete_document(str(document.id))  # first, so no search result can outlive the document
    db.delete(document)  # its pages and chunks are deleted too
    db.commit()
    logger.info("document deleted", extra={"document_id": str(document_id)})
    return Response(status_code=204)
