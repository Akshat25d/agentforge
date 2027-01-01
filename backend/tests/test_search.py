import uuid

from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.db.models import Document
from app.rag.vector_store import VectorPoint, VectorStore
from tests.env import Env
from tests.pdf_factory import make_pdf

MANUAL = [
    "Setup\nPlug in the power adapter and wait for the light to turn white.",
    "Factory reset\nPress and hold the reset button with a pin for ten seconds "
    "to restore factory settings.",
    "Warranty\nThe warranty lasts twenty four months from the date of purchase.",
]
POLICY = [
    "Returns\nYou may return the product within thirty days for a refund to your payment method.",
    "Faulty items\nExchange faulty products within forty five days of delivery.",
]


def upload_and_index(env: Env, pages: list[str], filename: str) -> str:
    document_id = env.upload(make_pdf(pages), filename=filename).json()["id"]
    assert env.client.post(f"/documents/{document_id}/index").status_code == 200
    return document_id


def search(env: Env, query: str, **extra):
    return env.client.post("/search", json={"query": query, "top_k": 3, **extra})


def vector_search(env: Env, query: str, **extra):
    return search(env, query, mode="vector", rerank=False, **extra)


def test_indexing_marks_the_document_and_records_the_model():
    env = Env()
    document_id = env.upload(make_pdf(MANUAL)).json()["id"]
    result = env.client.post(f"/documents/{document_id}/index")
    assert result.status_code == 200
    assert result.json()["chunk_count"] == 3
    assert result.json()["embedding_model"] == "fake-hash-256"
    document = env.client.get(f"/documents/{document_id}").json()
    assert document["status"] == "indexed"
    assert document["embedding_model"] == "fake-hash-256"


def test_search_finds_the_right_page_and_names_the_file():
    env = Env()
    upload_and_index(env, MANUAL, "guide.pdf")
    body = search(env, "how do I factory reset with the reset button").json()
    top = body["results"][0]
    assert top["page_number"] == 2
    assert top["filename"] == "guide.pdf"
    assert "reset button" in top["text"]
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_vector_search_before_anything_is_indexed_returns_nothing():
    env = Env()
    env.upload(make_pdf(MANUAL))
    response = vector_search(env, "factory reset")
    assert response.status_code == 200
    assert response.json()["results"] == []


def test_search_can_be_limited_to_one_document():
    env = Env()
    upload_and_index(env, MANUAL, "guide.pdf")
    policy_id = upload_and_index(env, POLICY, "policy.pdf")
    everything = search(env, "return the product for a refund").json()["results"]
    assert {r["filename"] for r in everything} == {"guide.pdf", "policy.pdf"}
    only_policy = search(env, "warranty", document_id=policy_id).json()["results"]
    assert {r["filename"] for r in only_policy} == {"policy.pdf"}


def test_search_input_is_validated():
    env = Env()
    assert env.client.post("/search", json={"query": ""}).status_code == 422
    assert env.client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422
    assert env.client.post("/search", json={"query": "x", "top_k": 99}).status_code == 422
    assert env.client.post("/search", json={"query": "x" * 501}).status_code == 422


def test_search_never_returns_another_workspaces_chunks():
    env = Env()
    upload_and_index(env, MANUAL, "guide.pdf")
    vector = env.embedder.embed_query("factory reset button")
    env.store.ensure_collection(env.embedder.model, env.embedder.dimension)
    env.store.upsert_document(
        env.embedder.model, "someone-else", "other-doc", [VectorPoint(777, vector, 1, 0)]
    )
    ids = {r["chunk_id"] for r in vector_search(env, "factory reset button").json()["results"]}
    assert 777 not in ids


def test_search_skips_vectors_whose_chunk_no_longer_exists():
    env = Env()
    upload_and_index(env, MANUAL, "guide.pdf")
    vector = env.embedder.embed_query("factory reset button")
    env.store.upsert_document(
        env.embedder.model, "default", "ghost-doc", [VectorPoint(999999, vector, 1, 0)]
    )
    results = vector_search(env, "factory reset button").json()["results"]
    assert results and all(r["chunk_id"] != 999999 for r in results)


def test_indexing_a_document_without_chunks_gives_409():
    env = Env()
    document_id = env.upload(make_pdf(MANUAL)).json()["id"]
    with Session(env.engine) as session:
        from sqlalchemy import delete

        from app.db.models import Chunk

        session.execute(delete(Chunk))
        session.commit()
    response = env.client.post(f"/documents/{document_id}/index")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_not_chunked"


def test_indexing_unknown_document_gives_404():
    assert Env().client.post(f"/documents/{uuid.uuid4()}/index").status_code == 404


def test_reindexing_does_not_duplicate_results():
    env = Env()
    document_id = upload_and_index(env, MANUAL, "guide.pdf")
    env.client.post(f"/documents/{document_id}/index")
    results = env.client.post("/search", json={"query": "warranty", "top_k": 20}).json()["results"]
    assert len(results) == 3


def test_rechunk_removes_vectors_and_resets_status():
    env = Env()
    document_id = upload_and_index(env, MANUAL, "guide.pdf")
    assert env.client.post(f"/documents/{document_id}/rechunk").status_code == 200
    document = env.client.get(f"/documents/{document_id}").json()
    assert document["status"] == "chunked"
    assert document["embedding_model"] is None
    assert vector_search(env, "factory reset").json()["results"] == []


def test_deleting_a_document_removes_its_vectors():
    env = Env()
    document_id = upload_and_index(env, MANUAL, "guide.pdf")
    other_id = upload_and_index(env, POLICY, "policy.pdf")
    assert env.client.delete(f"/documents/{document_id}").status_code == 204
    results = env.client.post("/search", json={"query": "reset", "top_k": 20}).json()["results"]
    assert results and {r["document_id"] for r in results} == {other_id}


def test_index_pending_works_through_documents_in_batches():
    env = Env()
    env.upload(make_pdf(MANUAL))
    env.upload(make_pdf(POLICY))
    first = env.client.post("/documents/index-pending?batch=1").json()
    assert len(first["indexed"]) == 1
    assert first["remaining"] == 1
    second = env.client.post("/documents/index-pending?batch=1").json()
    assert len(second["indexed"]) == 1
    assert second["remaining"] == 0
    third = env.client.post("/documents/index-pending").json()
    assert third == {"indexed": [], "remaining": 0}


def test_documents_indexed_with_another_model_count_as_pending():
    env = Env()
    document_id = upload_and_index(env, MANUAL, "guide.pdf")
    with Session(env.engine) as session:
        session.get(Document, uuid.UUID(document_id)).embedding_model = "some/old-model"
        session.commit()
    assert env.client.post("/documents/index-pending").json()["remaining"] == 0
    document = env.client.get(f"/documents/{document_id}").json()
    assert document["embedding_model"] == "fake-hash-256"


def test_search_index_outage_gives_a_clean_503_and_keeps_the_document():
    class Down:
        def __getattr__(self, name):
            raise ConnectionError("qdrant is down")

    env = Env(store=VectorStore(Down()))
    document_id = env.upload(make_pdf(MANUAL)).json()["id"]  # uploading needs no index
    index = env.client.post(f"/documents/{document_id}/index")
    assert index.status_code == 503
    assert index.json()["error"]["code"] == "search_index_unavailable"
    assert env.client.delete(f"/documents/{document_id}").status_code == 503
    assert env.client.get(f"/documents/{document_id}").status_code == 200  # nothing was lost


def test_separate_environments_do_not_share_an_index():
    first, second = Env(), Env()
    upload_and_index(first, MANUAL, "guide.pdf")
    assert vector_search(second, "factory reset").json()["results"] == []
    assert isinstance(first.store._client, QdrantClient)
