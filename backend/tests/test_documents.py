import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.documents import safe_filename
from app.config import Settings
from app.db.base import Base
from app.db.models import Chunk, Document, Page
from app.db.session import get_db
from app.main import create_app
from tests.pdf_factory import make_pdf


class Env:
    """A test app with its own empty in-memory database."""

    def __init__(self, **settings_overrides) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,  # one shared in-memory database for all threads
        )
        Base.metadata.create_all(self.engine)
        self.app = create_app(Settings(_env_file=None, **settings_overrides))
        self.app.dependency_overrides[get_db] = self._session
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def _session(self):
        with Session(self.engine) as session:
            yield session

    def upload(self, data: bytes, filename: str = "test.pdf"):
        return self.client.post("/documents", files={"file": (filename, data, "application/pdf")})

    def count(self, model) -> int:
        with Session(self.engine) as session:
            return session.scalar(select(func.count()).select_from(model))


@pytest.fixture
def env() -> Env:
    return Env()


def test_upload_stores_document_and_pages(env):
    response = env.upload(make_pdf(["Hello page one", "Hello page two", "Hello page three"]))
    body = response.json()
    assert response.status_code == 201
    assert body["page_count"] == 3
    assert body["char_count"] == len("Hello page one") + len("Hello page two") + len(
        "Hello page three"
    )
    assert body["filename"] == "test.pdf"
    assert body["duplicate"] is False
    assert env.count(Page) == 3


def test_pages_can_be_read_back(env):
    document_id = env.upload(make_pdf(["Alpha", "Beta"])).json()["id"]
    page = env.client.get(f"/documents/{document_id}/pages/2").json()
    assert page["text"] == "Beta"
    assert page["page_number"] == 2


def test_same_file_twice_returns_existing_document(env):
    pdf = make_pdf(["Same content"])
    first = env.upload(pdf).json()
    second = env.upload(pdf, filename="renamed.pdf")
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["id"] == first["id"]
    assert env.count(Document) == 1


def test_list_documents_newest_first(env):
    env.upload(make_pdf(["one"]))
    second = env.upload(make_pdf(["two"])).json()["id"]
    listing = env.client.get("/documents").json()
    assert len(listing) == 2
    assert listing[0]["id"] == second


def test_not_a_pdf_is_rejected(env):
    response = env.upload(b"just some text", filename="notes.txt")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_pdf"
    assert env.count(Document) == 0


def test_empty_file_is_rejected(env):
    response = env.upload(b"")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_file"


def test_pdf_without_text_is_rejected(env):
    response = env.upload(make_pdf(["", ""]))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "no_text_found"
    assert env.count(Document) == 0


def test_oversized_file_is_rejected():
    env = Env(max_upload_bytes=200)
    response = env.upload(make_pdf(["x" * 500]))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_too_many_pages_is_rejected():
    env = Env(max_pdf_pages=2)
    response = env.upload(make_pdf(["a", "b", "c"]))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "too_many_pages"


def test_missing_file_field_is_a_validation_error(env):
    response = env.client.post("/documents")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_folder_parts_are_removed_from_filename(env):
    body = env.upload(make_pdf(["x"]), filename="..\\..\\secret\\report.pdf").json()
    assert body["filename"] == "report.pdf"


def test_safe_filename_cleans_odd_names():
    assert safe_filename("a/b/c.pdf") == "c.pdf"
    assert safe_filename("re\x01port\x7f.pdf") == "report.pdf"
    assert safe_filename("") == "document.pdf"
    assert safe_filename(None) == "document.pdf"
    assert len(safe_filename("x" * 400 + ".pdf")) == 255


def test_unknown_document_and_page_give_404(env):
    assert env.client.get(f"/documents/{uuid.uuid4()}").status_code == 404
    document_id = env.upload(make_pdf(["only page"])).json()["id"]
    missing_page = env.client.get(f"/documents/{document_id}/pages/9")
    assert missing_page.status_code == 404
    assert missing_page.json()["error"]["code"] == "page_not_found"
    assert env.client.get(f"/documents/{document_id}/pages/0").status_code == 422


def test_bad_document_id_is_a_validation_error(env):
    assert env.client.get("/documents/not-a-uuid").status_code == 422


def test_delete_removes_document_and_its_pages(env):
    document_id = env.upload(make_pdf(["a", "b"])).json()["id"]
    assert env.client.delete(f"/documents/{document_id}").status_code == 204
    assert env.client.get(f"/documents/{document_id}").status_code == 404
    assert env.count(Document) == 0
    assert env.count(Page) == 0


def test_other_workspaces_documents_are_invisible(env):
    with Session(env.engine) as session:
        other = Document(
            workspace_id="someone-else",
            filename="private.pdf",
            sha256="0" * 64,
            size_bytes=1,
            page_count=1,
            char_count=1,
        )
        other.pages = [Page(page_number=1, text="secret")]
        session.add(other)
        session.commit()
        other_id = other.id

    assert env.client.get(f"/documents/{other_id}").status_code == 404
    assert env.client.get(f"/documents/{other_id}/pages/1").status_code == 404
    assert env.client.delete(f"/documents/{other_id}").status_code == 404
    assert env.client.get("/documents").json() == []
    assert env.count(Document) == 1  # still there, untouched


# ---------------------------------------------------------------- chunks (Day 9)


def guide_pages(count: int = 4) -> list[str]:
    """Pages with a header and a footer, like a real manual."""
    return [
        "ACME Router Guide\n"
        + "\n".join(
            f"Fact {n}-{i}: the setting called item {n}-{i} has value {n * 10 + i}."
            for i in range(1, 6)
        )
        + f"\nPage {n}"
        for n in range(1, count + 1)
    ]


def test_upload_creates_chunks_without_headers_or_footers(env):
    body = env.upload(make_pdf(guide_pages())).json()
    assert body["status"] == "chunked"
    assert body["chunk_count"] >= 4

    chunks = env.client.get(f"/documents/{body['id']}/chunks").json()
    assert len(chunks) == body["chunk_count"]
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0]["page_number"] == 1
    assert chunks[-1]["page_number"] == 4
    assert not any("ACME Router Guide" in c["text"] or "Page 2" in c["text"] for c in chunks)
    assert env.count(Chunk) == len(chunks)


def test_chunks_keep_the_right_page_number(env):
    body = env.upload(make_pdf(guide_pages())).json()
    for chunk in env.client.get(f"/documents/{body['id']}/chunks").json():
        assert f"Fact {chunk['page_number']}-" in chunk["text"]


def test_chunks_can_be_paged(env):
    body = env.upload(make_pdf(guide_pages())).json()
    first = env.client.get(f"/documents/{body['id']}/chunks?limit=2").json()
    second = env.client.get(f"/documents/{body['id']}/chunks?limit=2&offset=2").json()
    assert [c["chunk_index"] for c in first] == [0, 1]
    assert [c["chunk_index"] for c in second] == [2, 3]


def test_rechunk_with_smaller_size_makes_more_chunks(env):
    body = env.upload(make_pdf(guide_pages())).json()
    result = env.client.post(f"/documents/{body['id']}/rechunk?chunk_size=200&chunk_overlap=20")
    assert result.status_code == 200
    assert result.json()["chunk_count"] > body["chunk_count"]
    assert result.json()["chunk_size"] == 200
    assert env.count(Chunk) == result.json()["chunk_count"]  # old chunks were replaced
    assert (
        env.client.get(f"/documents/{body['id']}").json()["chunk_count"]
        == result.json()["chunk_count"]
    )


def test_rechunk_repairs_a_document_that_has_no_chunks(env):
    body = env.upload(make_pdf(guide_pages())).json()
    with Session(env.engine) as session:  # simulate a document stored before chunking existed
        session.execute(delete(Chunk))
        document = session.get(Document, uuid.UUID(body["id"]))
        document.chunk_count = 0
        document.status = "extracted"
        session.commit()

    result = env.client.post(f"/documents/{body['id']}/rechunk")
    assert result.json()["chunk_count"] == body["chunk_count"]
    assert env.client.get(f"/documents/{body['id']}").json()["status"] == "chunked"


def test_rechunk_rejects_overlap_bigger_than_size(env):
    document_id = env.upload(make_pdf(guide_pages())).json()["id"]
    response = env.client.post(f"/documents/{document_id}/rechunk?chunk_size=300&chunk_overlap=400")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_chunk_settings"
    assert env.client.post(f"/documents/{document_id}/rechunk?chunk_size=50").status_code == 422


def test_unknown_document_chunks_give_404(env):
    assert env.client.get(f"/documents/{uuid.uuid4()}/chunks").status_code == 404
    assert env.client.post(f"/documents/{uuid.uuid4()}/rechunk").status_code == 404


def test_deleting_a_document_deletes_its_chunks(env):
    document_id = env.upload(make_pdf(guide_pages())).json()["id"]
    assert env.count(Chunk) > 0
    env.client.delete(f"/documents/{document_id}")
    assert env.count(Chunk) == 0


def test_other_workspaces_chunks_are_invisible(env):
    with Session(env.engine) as session:
        other = Document(
            id=uuid.uuid4(),
            workspace_id="someone-else",
            filename="private.pdf",
            sha256="1" * 64,
            size_bytes=1,
            page_count=1,
            char_count=6,
        )
        session.add(other)
        session.flush()
        session.add(
            Chunk(
                document_id=other.id,
                workspace_id="someone-else",
                chunk_index=0,
                page_number=1,
                text="secret",
                char_count=6,
            )
        )
        session.commit()
        other_id = other.id

    assert env.client.get(f"/documents/{other_id}/chunks").status_code == 404
    assert env.client.post(f"/documents/{other_id}/rechunk").status_code == 404
