"""Turns page text into search-sized chunks. Pure functions, no database.

Steps:
1. remove_repeated_edges: drop headers, footers and page numbers that repeat on most pages.
2. split_text: cut one page into pieces of about `size` characters, preferring to cut at
   paragraph, line and sentence boundaries, with a little overlap between neighbours.
3. build_chunks: do both for a whole document and number the chunks.

Chunks never cross a page boundary, so every chunk has exactly one page number to cite.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from app.rag.text import strip_control_chars

# Try the biggest natural break first, then smaller ones.
SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    page_number: int
    text: str


_PAGE_NUMBER_LINE = re.compile(r"^\W*\d{1,4}(\s*(of|/)\s*\d{1,4})?\W*$")  # "7", "- 7 -", "7 of 10"
_PAGE_AT_END = re.compile(r"\bpage\s+\d{1,4}(\s+(of|/)\s+\d{1,4})?\W*$")  # "Guide Page 7"
_PAGE_AT_START = re.compile(r"^page\s+\d{1,4}(\s+(of|/)\s+\d{1,4})?(?=\W|$)")  # "Page 7 | Guide"


def _fingerprint(line: str) -> str:
    """Make 'Page 3' and 'Page 7' look the same so repeats can be counted.

    Only page numbers at the start or end of a line are treated this way. Other digits are kept,
    so 'Item 3: value 30' and 'Item 4: value 40' stay different, and a sentence that merely
    mentions "page 3" is never mistaken for a footer.
    """
    text = re.sub(r"\s+", " ", line.strip().lower())
    if _PAGE_NUMBER_LINE.match(text):
        return "#"
    text = _PAGE_AT_END.sub("page #", text)
    return _PAGE_AT_START.sub("page #", text)


def _edge_indexes(lines: list[str], edge_lines: int) -> set[int]:
    """Positions of the first and last few non-empty lines of a page."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return set(filled[:edge_lines]) | set(filled[-edge_lines:])


def remove_repeated_edges(
    pages: list[str],
    edge_lines: int = 3,
    min_pages: int = 3,
    min_share: float = 0.5,
) -> list[str]:
    """Remove lines at the top or bottom of pages that repeat on at least half of the pages.

    Only edge lines are considered, so a sentence that repeats in the middle of a
    page is never touched. Documents with fewer than `min_pages` pages are left alone,
    because with so few pages we cannot tell a footer from a coincidence.
    """
    if len(pages) < min_pages:
        return pages

    counts: Counter[str] = Counter()
    for text in pages:
        lines = text.split("\n")
        seen = {_fingerprint(lines[i]) for i in _edge_indexes(lines, edge_lines)}
        counts.update(key for key in seen if key)  # count each line once per page

    threshold = max(min_pages, math.ceil(len(pages) * min_share))
    boilerplate = {key for key, count in counts.items() if count >= threshold}
    if not boilerplate:
        return pages

    cleaned = []
    for text in pages:
        lines = text.split("\n")
        drop = {
            i for i in _edge_indexes(lines, edge_lines) if _fingerprint(lines[i]) in boilerplate
        }
        cleaned.append("\n".join(line for i, line in enumerate(lines) if i not in drop).strip())
    return cleaned


def _spans(text: str, start: int, end: int, size: int, separators: tuple[str, ...]):
    """Cut text[start:end] into (start, end) pieces that are each at most `size` long."""
    if end - start <= size:
        return [(start, end)]
    if not separators:  # no natural break left: cut at a fixed length
        return [(i, min(i + size, end)) for i in range(start, end, size)]

    separator, rest = separators[0], separators[1:]
    spans = []
    position = start
    while position < end:
        found = text.find(separator, position, end)
        piece_end = end if found == -1 else found + len(separator)  # keep the break with the piece
        spans.extend(_spans(text, position, piece_end, size, rest))
        position = piece_end
    return spans


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split one page into chunks of about `size` characters, overlapping by up to `overlap`."""
    if overlap >= size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    text = text.strip()
    if not text:
        return []

    spans = _spans(text, 0, len(text), size, SEPARATORS)

    # Pack whole spans into chunks, then step back a little so neighbours share some text.
    chunks: list[tuple[int, int]] = []
    i = 0
    while i < len(spans):
        j = i
        start, end = spans[i]
        while j + 1 < len(spans) and spans[j + 1][1] - start <= size:
            j += 1
            end = spans[j][1]
        chunks.append((start, end))
        if j + 1 >= len(spans):
            break
        k = j + 1
        while k - 1 > i and end - spans[k - 1][0] <= overlap:
            k -= 1
        i = k

    # A last chunk that adds almost nothing new is folded into the one before it.
    if len(chunks) >= 2 and chunks[-1][1] - chunks[-2][1] < size * 0.2:
        chunks[-2] = (chunks[-2][0], chunks[-1][1])
        chunks.pop()

    pieces = (text[a:b].strip() for a, b in chunks)
    return [piece for piece in pieces if piece]


def build_chunks(page_texts: list[str], size: int, overlap: int) -> list[ChunkData]:
    """Chunk a whole document. Page numbers start at 1; chunk numbers start at 0."""
    cleaned = remove_repeated_edges([strip_control_chars(text) for text in page_texts])
    chunks: list[ChunkData] = []
    for page_number, text in enumerate(cleaned, start=1):
        for piece in split_text(text, size, overlap):
            chunks.append(ChunkData(len(chunks), page_number, piece))
    return chunks
