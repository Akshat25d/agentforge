import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import Chunk, Document
from app.rag.keyword_search import KeywordIndex, stem, tokenize

# ---------------------------------------------------------------- tokens


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("How do I Reset the Router?") == ["reset", "router"]


def test_glued_terms_are_kept_whole_and_split():
    tokens = tokenize("the 24-month warranty")
    assert {"24-month", "24", "month", "warranty"} <= set(tokens)


def test_ip_addresses_stay_searchable_as_a_whole():
    assert "192.168.8.1" in tokenize("Open 192.168.8.1 in a browser")


def test_plural_words_match_their_singular():
    assert tokenize("lights") == tokenize("light")
    assert stem("months") == "month"
    assert stem("batteries") == "battery"
    assert stem("class") == "class"
    assert stem("usb") == "usb"
    assert stem("3") == "3"


# ---------------------------------------------------------------- BM25 over the database


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def add_document(db: Session, workspace: str, texts: list[str]) -> tuple[uuid.UUID, list[int]]:
    document = Document(
        id=uuid.uuid4(),
        workspace_id=workspace,
        filename="f.pdf",
        sha256=uuid.uuid4().hex * 2,
        size_bytes=1,
        page_count=1,
        char_count=1,
    )
    db.add(document)
    db.flush()
    chunks = [
        Chunk(
            document_id=document.id,
            workspace_id=workspace,
            chunk_index=i,
            page_number=1,
            text=text,
            char_count=len(text),
        )
        for i, text in enumerate(texts)
    ]
    db.add_all(chunks)
    db.commit()
    return document.id, [chunk.id for chunk in chunks]


def test_rare_exact_term_ranks_first(db):
    _, ids = add_document(
        db,
        "ws",
        [
            "The router has four ports and supports WPA3 security.",
            "Open 192.168.8.1 in a browser to reach the admin page.",
            "Guests can use the guest network for up to twenty devices.",
        ],
    )
    hits = KeywordIndex().search(db, "ws", "what is the address 192.168.8.1", limit=3)
    assert hits[0].chunk_id == ids[1]


def test_plural_query_finds_singular_text(db):
    _, ids = add_document(
        db, "ws", ["A 24-month limited warranty applies.", "Unrelated text here."]
    )
    hits = KeywordIndex().search(db, "ws", "how many months of warranty", limit=3)
    assert hits[0].chunk_id == ids[0]


def test_scores_are_sorted_and_limit_is_respected(db):
    add_document(db, "ws", [f"router reset page {n} router" * n for n in range(1, 8)])
    hits = KeywordIndex().search(db, "ws", "router reset", limit=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_no_match_or_only_stopwords_gives_nothing(db):
    add_document(db, "ws", ["The router has ports."])
    index = KeywordIndex()
    assert index.search(db, "ws", "banana bread", limit=5) == []
    assert index.search(db, "ws", "the and of", limit=5) == []


def test_empty_workspace_gives_nothing(db):
    assert KeywordIndex().search(db, "nobody", "router", limit=5) == []


def test_search_can_be_limited_to_one_document(db):
    first, first_ids = add_document(db, "ws", ["reset the router"])
    second, second_ids = add_document(db, "ws", ["reset the modem"])
    index = KeywordIndex()
    assert {h.chunk_id for h in index.search(db, "ws", "reset", limit=5)} == {
        first_ids[0],
        second_ids[0],
    }
    only_second = index.search(db, "ws", "reset", limit=5, document_id=str(second))
    assert [h.chunk_id for h in only_second] == second_ids
    assert first != second


def test_other_workspaces_are_invisible(db):
    add_document(db, "someone-else", ["secret router reset instructions"])
    assert KeywordIndex().search(db, "ws", "router reset", limit=5) == []


def test_index_follows_changes_in_the_database(db):
    index = KeywordIndex()
    document_id, ids = add_document(db, "ws", ["first chunk about routers"])
    assert [h.chunk_id for h in index.search(db, "ws", "router", limit=5)] == ids

    _, new_ids = add_document(db, "ws", ["second chunk about routers and warranty"])
    found = {h.chunk_id for h in index.search(db, "ws", "router", limit=5)}
    assert found == {*ids, *new_ids}

    db.query(Chunk).filter(Chunk.document_id == document_id).delete()
    db.commit()
    assert {h.chunk_id for h in index.search(db, "ws", "router", limit=5)} == set(new_ids)
