import pytest
from qdrant_client import QdrantClient

from app.errors import AppError
from app.rag.vector_store import COLLECTION_PREFIX, VectorPoint, VectorStore, collection_name

MODEL = "test/model-1"


def unit(*values: float) -> list[float]:
    length = sum(v * v for v in values) ** 0.5
    return [v / length for v in values]


@pytest.fixture
def store() -> VectorStore:
    return VectorStore(QdrantClient(":memory:"))


def add(store: VectorStore, workspace: str, document: str, points: list[VectorPoint]) -> None:
    store.ensure_collection(MODEL, 3)
    store.upsert_document(MODEL, workspace, document, points)


def test_collection_name_is_safe_and_depends_on_the_model():
    assert collection_name("BAAI/bge-small-en-v1.5") == "chunks_baai_bge_small_en_v1_5"
    assert collection_name("a") != collection_name("b")


def test_ensure_collection_can_run_twice_but_rejects_other_sizes(store):
    store.ensure_collection(MODEL, 3)
    store.ensure_collection(MODEL, 3)
    with pytest.raises(AppError) as info:
        store.ensure_collection(MODEL, 5)
    assert info.value.code == "embedding_dimension_mismatch"


def test_search_returns_nearest_first(store):
    add(
        store,
        "ws",
        "doc-1",
        [
            VectorPoint(1, unit(1, 0, 0), page_number=1, chunk_index=0),
            VectorPoint(2, unit(0, 1, 0), page_number=2, chunk_index=1),
            VectorPoint(3, unit(1, 1, 0), page_number=3, chunk_index=2),
        ],
    )
    hits = store.search(MODEL, unit(1, 0.1, 0), "ws", limit=3)
    assert [hit.chunk_id for hit in hits] == [1, 3, 2]
    assert hits[0].score > hits[1].score > hits[2].score


def test_search_only_sees_its_own_workspace_and_document(store):
    add(store, "ws-a", "doc-a", [VectorPoint(1, unit(1, 0, 0), 1, 0)])
    add(store, "ws-b", "doc-b", [VectorPoint(2, unit(1, 0, 0), 1, 0)])
    assert [h.chunk_id for h in store.search(MODEL, unit(1, 0, 0), "ws-a", limit=5)] == [1]
    assert store.search(MODEL, unit(1, 0, 0), "ws-a", limit=5, document_id="doc-b") == []
    assert [
        h.chunk_id for h in store.search(MODEL, unit(1, 0, 0), "ws-b", limit=5, document_id="doc-b")
    ] == [2]


def test_search_on_a_missing_collection_is_empty(store):
    assert store.search("never/created", unit(1, 0, 0), "ws", limit=5) == []


def test_upserting_again_removes_stale_points_of_that_document_only(store):
    add(
        store,
        "ws",
        "doc-1",
        [VectorPoint(1, unit(1, 0, 0), 1, 0), VectorPoint(2, unit(0, 1, 0), 1, 1)],
    )
    add(store, "ws", "doc-2", [VectorPoint(10, unit(1, 0, 0), 1, 0)])
    add(store, "ws", "doc-1", [VectorPoint(3, unit(1, 0, 0), 1, 0)])  # a re-chunked doc-1
    ids = {h.chunk_id for h in store.search(MODEL, unit(1, 0, 0), "ws", limit=10)}
    assert ids == {3, 10}


def test_delete_document_removes_it_from_every_model_collection(store):
    for model in ("model/one", "model/two"):
        store.ensure_collection(model, 3)
        store.upsert_document(model, "ws", "doc-1", [VectorPoint(1, unit(1, 0, 0), 1, 0)])
        store.upsert_document(model, "ws", "doc-2", [VectorPoint(2, unit(1, 0, 0), 1, 0)])
    store.delete_document("doc-1")
    for model in ("model/one", "model/two"):
        assert [h.chunk_id for h in store.search(model, unit(1, 0, 0), "ws", limit=5)] == [2]
    assert COLLECTION_PREFIX in collection_name("model/one")


def test_qdrant_failures_become_one_safe_error():
    class Broken:
        def collection_exists(self, name):
            raise ConnectionError("secret internal detail")

    with pytest.raises(AppError) as info:
        VectorStore(Broken()).search(MODEL, unit(1, 0, 0), "ws", limit=3)
    assert info.value.status_code == 503
    assert info.value.code == "search_index_unavailable"
    assert "secret" not in info.value.message
