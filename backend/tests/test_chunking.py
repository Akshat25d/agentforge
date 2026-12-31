import pytest

from app.rag.chunking import build_chunks, remove_repeated_edges, split_text

FOOTER = "Acme Router Guide\nPage {n}"


def make_pages(count: int) -> list[str]:
    return [
        f"Body text of page {n}. It has its own sentences.\n{FOOTER.format(n=n)}"
        for n in range(1, count + 1)
    ]


# ---------------------------------------------------------------- repeated headers and footers


def test_repeated_footer_and_page_numbers_are_removed():
    cleaned = remove_repeated_edges(make_pages(5))
    assert len(cleaned) == 5
    for n, text in enumerate(cleaned, start=1):
        assert text == f"Body text of page {n}. It has its own sentences."


def test_repeated_header_at_the_top_is_removed_too():
    pages = [f"ACME CONFIDENTIAL\nReal content number {n} here." for n in range(1, 5)]
    assert remove_repeated_edges(pages) == [f"Real content number {n} here." for n in range(1, 5)]


def test_short_documents_are_left_alone():
    pages = make_pages(2)
    assert remove_repeated_edges(pages) == pages


def test_a_line_repeated_in_the_middle_of_pages_is_kept():
    pages = [
        f"Intro {n}\nSecond {n}\nThird {n}\nFourth {n}\nThe warranty is 24 months.\n"
        f"Sixth {n}\nSeventh {n}\nEighth {n}\nNinth {n}"
        for n in range(1, 5)
    ]
    assert all("The warranty is 24 months." in text for text in remove_repeated_edges(pages))


def test_lines_that_repeat_on_only_a_few_pages_are_kept():
    pages = make_pages(6)
    pages[0] = "Special note\n" + pages[0]
    pages[1] = "Special note\n" + pages[1]
    assert "Special note" in remove_repeated_edges(pages)[0]


def test_templated_lines_that_differ_only_in_digits_are_kept():
    pages = [f"Item {n}-1: value {n}0\nItem {n}-2: value {n}5\nPage {n}" for n in range(1, 6)]
    cleaned = remove_repeated_edges(pages)
    assert all(f"Item {n}-1: value {n}0" in cleaned[n - 1] for n in range(1, 6))
    assert not any("Page" in text for text in cleaned)


def test_page_number_styles_are_recognised():
    pages = [f"Real words on page {n} of the book\n{n} of 5" for n in range(1, 6)]
    assert all("of 5" not in text for text in remove_repeated_edges(pages))
    pages = [f"Real words on page {n} of the book\n- {n} -" for n in range(1, 6)]
    assert all(text.count("-") == 0 for text in remove_repeated_edges(pages))


def test_sentences_that_mention_a_page_are_kept():
    pages = [
        f"See page {n} for details about the topic.\nOther content {n}\nPage {n}"
        for n in range(1, 6)
    ]
    cleaned = remove_repeated_edges(pages)
    assert all(f"See page {n} for details" in cleaned[n - 1] for n in range(1, 6))


def test_page_number_first_footer_style_is_removed():
    pages = [f"Words {n} here.\nPage {n} | Acme Guide" for n in range(1, 6)]
    assert all("Acme Guide" not in text for text in remove_repeated_edges(pages))


def test_page_that_is_only_boilerplate_becomes_empty():
    pages = make_pages(4)
    pages[2] = FOOTER.format(n=3)
    assert remove_repeated_edges(pages)[2] == ""


# ---------------------------------------------------------------- splitting one page


def test_short_text_is_one_chunk():
    assert split_text("A short page.", size=800, overlap=150) == ["A short page."]


def test_empty_text_gives_no_chunks():
    assert split_text("  \n  ", size=800, overlap=150) == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("anything", size=100, overlap=100)


def sentences(count: int) -> str:
    return " ".join(f"This is sentence number {n} of the test page." for n in range(count))


def test_long_text_is_split_into_bounded_chunks():
    chunks = split_text(sentences(60), size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(chunk) <= 300 * 1.25 for chunk in chunks)


def test_chunks_start_at_sentence_boundaries_when_possible():
    chunks = split_text(sentences(60), size=300, overlap=60)
    assert all(chunk.startswith("This is sentence") for chunk in chunks)
    assert all(chunk.endswith("page.") for chunk in chunks)


def test_neighbouring_chunks_overlap():
    chunks = split_text(sentences(60), size=300, overlap=100)
    for first, second in zip(chunks, chunks[1:], strict=False):
        assert second.split(". ")[0] in first


def test_no_content_is_lost():
    text = sentences(60)
    chunks = split_text(text, size=300, overlap=60)
    for n in range(60):
        assert any(f"sentence number {n} of" in chunk for chunk in chunks)


def test_text_without_any_breaks_is_cut_at_a_fixed_length():
    chunks = split_text("x" * 1000, size=300, overlap=50)
    assert len(chunks) >= 3
    assert all(len(chunk) <= 300 * 1.25 for chunk in chunks)
    assert sum(len(chunk) for chunk in chunks) >= 1000


def test_lines_are_kept_together_when_they_fit():
    text = "\n".join(f"Line {n}: some words to fill the line up." for n in range(30))
    chunks = split_text(text, size=300, overlap=0)
    assert all(not chunk.startswith(" ") for chunk in chunks)
    assert "\n" in chunks[0]


# ---------------------------------------------------------------- whole documents


def test_build_chunks_numbers_chunks_and_pages():
    pages = ["First page " + sentences(20), "", "Third page short text."]
    chunks = build_chunks(pages, size=300, overlap=50)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 3
    assert chunks[-1].text == "Third page short text."
    assert 2 not in {c.page_number for c in chunks}  # the empty page gives no chunk


def test_build_chunks_never_crosses_pages():
    pages = [sentences(15), sentences(15)]
    for chunk in build_chunks(pages, size=300, overlap=50):
        assert "sentence number" in chunk.text


def test_build_chunks_drops_footers():
    texts = [chunk.text for chunk in build_chunks(make_pages(5), size=800, overlap=150)]
    assert len(texts) == 5
    assert not any("Acme Router Guide" in text or "Page " in text for text in texts)


def test_build_chunks_strips_control_characters_from_older_stored_pages():
    chunks = build_chunks(["\x7f Check the cable.\x01 Then restart."], size=800, overlap=150)
    assert [c.text for c in chunks] == ["Check the cable. Then restart."]
