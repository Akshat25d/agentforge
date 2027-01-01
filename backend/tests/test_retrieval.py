import uuid

from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.models.base import LLMError
from app.rag.reranking import Reranker
from app.rag.retrieval import rrf_fuse
from app.rag.vector_store import VectorStore
from tests.env import Env
from tests.pdf_factory import make_pdf

GUIDE = [
    "Setup\nPlug in the power adapter. Open 192.168.8.1 in a browser to finish the setup.",
    "Factory reset\nPress and hold the reset button for ten seconds to restore factory settings.",
    "Warranty\nA 24-month limited warranty covers manufacturing defects only.",
]
POLICY = [
    "Returns\nReturn the product within thirty days of delivery to receive a refund.",
    "Exchanges\nFaulty products can be exchanged within forty five days of delivery.",
]


class ReverseReranker(Reranker):
    """Puts the last candidate first, so tests can see that re-ranking changes the order."""

    name = "reverse"

    def __init__(self) -> None:
        super().__init__("reverse")

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return [float(i) for i in range(len(texts))]


class BrokenReranker(Reranker):
    name = "broken"

    def __init__(self) -> None:
        super().__init__("broken")

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        raise LLMError("reranker exploded")


def load(env: Env, pages: list[str], name: str = "doc.pdf", index: bool = True) -> str:
    document_id = env.upload(make_pdf(pages), filename=name).json()["id"]
    if index:
        assert env.client.post(f"/documents/{document_id}/index").status_code == 200
    return document_id


def search(env: Env, query: str, **extra):
    return env.client.post("/search", json={"query": query, "top_k": 5, **extra}).json()


# ---------------------------------------------------------------- merging (RRF)


def test_rrf_puts_items_found_by_both_lists_first():
    fused = rrf_fuse([[1, 2, 3], [3, 4, 1]])
    assert [item for item, _ in fused][:2] == [1, 3]


def test_rrf_with_one_list_keeps_its_order():
    assert [item for item, _ in rrf_fuse([[7, 5, 9]])] == [7, 5, 9]


def test_rrf_scores_fall_with_rank_and_ties_are_stable():
    fused = rrf_fuse([[1, 2], [2, 1]])
    assert fused[0][1] == fused[1][1]
    assert [item for item, _ in fused] == [1, 2]  # same score: the lower id goes first


def test_rrf_with_nothing_gives_nothing():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


# ---------------------------------------------------------------- modes


def test_keyword_mode_works_before_anything_is_indexed():
    env = Env()
    load(env, GUIDE, index=False)
    body = search(env, "which address do I open 192.168.8.1", mode="keyword", rerank=False)
    assert body["mode"] == "keyword"
    assert body["results"][0]["page_number"] == 1
    assert body["results"][0]["keyword_score"] > 0
    assert body["results"][0]["vector_score"] is None


def test_vector_mode_finds_nothing_before_indexing():
    env = Env()
    load(env, GUIDE, index=False)
    assert search(env, "factory reset", mode="vector")["results"] == []


def test_vector_mode_reports_vector_scores_only():
    env = Env()
    load(env, GUIDE)
    top = search(env, "factory reset button", mode="vector", rerank=False)["results"][0]
    assert top["page_number"] == 2
    assert top["vector_score"] is not None
    assert top["keyword_score"] is None


def test_hybrid_reports_both_scores_for_chunks_found_by_both():
    env = Env()
    load(env, GUIDE)
    top = search(env, "factory reset button", rerank=False)["results"][0]
    assert top["page_number"] == 2
    assert top["vector_score"] is not None
    assert top["keyword_score"] is not None


def test_hybrid_includes_documents_that_are_not_vector_indexed_yet():
    env = Env()
    load(env, GUIDE, "guide.pdf", index=True)
    load(env, POLICY, "policy.pdf", index=False)
    found = search(env, "return the product for a refund within thirty days", rerank=False)
    assert "policy.pdf" in {r["filename"] for r in found["results"]}


def test_invalid_mode_is_rejected():
    env = Env()
    assert env.client.post("/search", json={"query": "x", "mode": "magic"}).status_code == 422


def test_top_k_is_respected_even_when_more_candidates_are_read():
    env = Env()
    load(env, GUIDE + POLICY)
    assert len(search(env, "router product warranty reset", top_k=2)["results"]) == 2


# ---------------------------------------------------------------- re-ranking


def test_reranking_reorders_results_and_reports_its_scores():
    env = Env(reranker=ReverseReranker())
    load(env, GUIDE)
    plain = search(env, "factory reset warranty setup", rerank=False)
    reranked = search(env, "factory reset warranty setup", rerank=True)
    assert plain["reranked"] is False
    assert reranked["reranked"] is True
    assert [r["chunk_id"] for r in reranked["results"]] == [
        r["chunk_id"] for r in reversed(plain["results"])
    ]
    assert all(r["rerank_score"] is not None for r in reranked["results"])
    assert reranked["results"][0]["score"] == reranked["results"][0]["rerank_score"]


def test_server_default_decides_when_rerank_is_not_given():
    env = Env(reranker=ReverseReranker(), rerank_by_default=False)
    load(env, GUIDE)
    assert search(env, "factory reset")["reranked"] is False
    assert search(env, "factory reset", rerank=True)["reranked"] is True


def test_broken_reranker_falls_back_to_the_merged_order_with_a_warning():
    env = Env(reranker=BrokenReranker())
    load(env, GUIDE)
    body = env.client.post("/search", json={"query": "factory reset", "rerank": True})
    assert body.status_code == 200
    assert body.json()["reranked"] is False
    assert "Re-ranking was unavailable" in body.json()["warnings"][0]
    assert body.json()["results"]


def test_asking_for_reranking_without_a_reranker_warns():
    env = Env(reranker=None)
    load(env, GUIDE)
    body = search(env, "factory reset", rerank=True)
    assert body["reranked"] is False
    assert "no re-ranker" in body["warnings"][0]


# ---------------------------------------------------------------- when helpers are down


class DownStore:
    def __getattr__(self, name):
        raise ConnectionError("qdrant is down")


def test_hybrid_search_survives_a_vector_index_outage():
    env = Env()
    load(env, GUIDE, index=False)
    env.store = VectorStore(DownStore())
    body = search(env, "factory reset button", rerank=False)
    assert body["results"][0]["page_number"] == 2
    assert "Vector search was unavailable" in body["warnings"][0]


def test_vector_mode_reports_the_outage_as_an_error():
    env = Env()
    load(env, GUIDE, index=False)
    env.store = VectorStore(DownStore())
    response = env.client.post("/search", json={"query": "factory reset", "mode": "vector"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "search_index_unavailable"


# ---------------------------------------------------------------- privacy


def test_keyword_search_never_returns_another_workspaces_text():
    env = Env()
    load(env, GUIDE)
    with Session(env.engine) as session:
        other = Document(
            id=uuid.uuid4(),
            workspace_id="someone-else",
            filename="private.pdf",
            sha256="2" * 64,
            size_bytes=1,
            page_count=1,
            char_count=10,
        )
        session.add(other)
        session.flush()
        session.add(
            Chunk(
                document_id=other.id,
                workspace_id="someone-else",
                chunk_index=0,
                page_number=1,
                text="confidential salary table for the reset team",
                char_count=44,
            )
        )
        session.commit()
    results = search(env, "reset salary", mode="keyword")["results"]
    assert results
    assert all("salary" not in r["text"] for r in results)
