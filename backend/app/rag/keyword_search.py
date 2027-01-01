"""Keyword search (BM25) over chunk text.

Vector search understands meaning but can miss exact terms such as "192.168.8.1", "WPA3" or
"150 rupees". Keyword search finds exactly those. We use both (see retrieval.py).

The index is built in memory from the chunks in Postgres and rebuilt automatically when the
chunks of a workspace change. That is simple and fast for tens of thousands of chunks. For a
much larger corpus, the same interface can be backed by Postgres full-text search instead.
"""

import math
import re
import threading
from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Chunk

STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in is it its of on or so "
    "that the their them then there these they this to was we what when where which who why "
    "will with you your".split()
)

# Words, plus things glued together by . _ : / - such as 192.168.8.1 or 24-month.
_TOKEN = re.compile(r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*")
_SPLIT = re.compile(r"[._:/-]")


def stem(word: str) -> str:
    """Very light plural handling, so 'months' matches 'month'."""
    if word.isdigit() or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("s"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase terms. A glued term like '24-month' is kept whole AND split into its parts."""
    tokens: list[str] = []
    for match in _TOKEN.findall(text.lower()):
        parts = _SPLIT.split(match)
        if len(parts) > 1:
            tokens.append(match)
            tokens.extend(stem(p) for p in parts if len(p) >= 2 and p not in STOPWORDS)
        elif match not in STOPWORDS:
            tokens.append(stem(match))
    return tokens


@dataclass(frozen=True)
class KeywordHit:
    chunk_id: int
    score: float


@dataclass
class _Index:
    chunk_ids: list[int]
    document_ids: list[str]
    lengths: list[int]
    postings: dict[str, list[tuple[int, int]]]  # term -> [(position in chunk_ids, count)]
    average_length: float


def _build(rows: list[tuple[int, object, str]]) -> _Index:
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    chunk_ids, document_ids, lengths = [], [], []
    for position, (chunk_id, document_id, text) in enumerate(rows):
        tokens = tokenize(text)
        chunk_ids.append(chunk_id)
        document_ids.append(str(document_id))
        lengths.append(len(tokens))
        counts: dict[str, int] = defaultdict(int)
        for token in tokens:
            counts[token] += 1
        for token, count in counts.items():
            postings[token].append((position, count))
    average = sum(lengths) / len(lengths) if lengths else 0.0
    return _Index(chunk_ids, document_ids, lengths, dict(postings), average)


class KeywordIndex:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._cache: dict[str, tuple[tuple, _Index]] = {}
        self._lock = threading.Lock()

    def _index_for(self, db: Session, workspace_id: str) -> _Index:
        # A cheap fingerprint of the workspace's chunks. It changes whenever they change,
        # because chunks are never edited: they are deleted and created again with new ids.
        fingerprint = tuple(
            db.execute(
                select(func.count(Chunk.id), func.max(Chunk.id), func.sum(Chunk.id)).where(
                    Chunk.workspace_id == workspace_id
                )
            ).one()
        )
        with self._lock:
            cached = self._cache.get(workspace_id)
            if cached and cached[0] == fingerprint:
                return cached[1]
            rows = db.execute(
                select(Chunk.id, Chunk.document_id, Chunk.text)
                .where(Chunk.workspace_id == workspace_id)
                .order_by(Chunk.id)
            ).all()
            index = _build([(row[0], row[1], row[2]) for row in rows])
            self._cache[workspace_id] = (fingerprint, index)
            return index

    def search(
        self,
        db: Session,
        workspace_id: str,
        query: str,
        limit: int,
        document_id: str | None = None,
    ) -> list[KeywordHit]:
        index = self._index_for(db, workspace_id)
        terms = list(dict.fromkeys(tokenize(query)))
        total = len(index.chunk_ids)
        if not terms or not total:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            postings = index.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, count in postings:
                if document_id is not None and index.document_ids[position] != document_id:
                    continue
                length_factor = (
                    1 - self._b + self._b * index.lengths[position] / index.average_length
                )
                scores[position] += (
                    idf * count * (self._k1 + 1) / (count + self._k1 * length_factor)
                )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [KeywordHit(index.chunk_ids[position], score) for position, score in ranked]
