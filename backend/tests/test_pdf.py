import pytest

from app.rag.pdf import PdfError, clean_text, extract_pages
from tests.pdf_factory import make_pdf


def test_extract_pages_returns_one_text_per_page():
    pages = extract_pages(make_pdf(["First page text", "Second page text"]), max_pages=10)
    assert pages == ["First page text", "Second page text"]


def test_extract_pages_keeps_empty_pages_in_place():
    pages = extract_pages(make_pdf(["One", "", "Three"]), max_pages=10)
    assert pages == ["One", "", "Three"]


def test_special_characters_survive():
    pages = extract_pages(make_pdf(["Price (in INR) is 5 \\ 10"]), max_pages=10)
    assert pages == ["Price (in INR) is 5 \\ 10"]


def test_clean_text_removes_nul_and_fixes_line_endings():
    assert clean_text("  a\x00b\r\nc\rd  ") == "ab\nc\nd"


def test_clean_text_removes_junk_control_characters_but_keeps_tabs_and_newlines():
    assert clean_text("\x7f Check\x01 this\tand\nthat") == "Check this\tand\nthat"


def test_not_a_pdf_is_rejected():
    with pytest.raises(PdfError) as info:
        extract_pages(b"hello, I am a text file", max_pages=10)
    assert info.value.code == "invalid_pdf"


def test_damaged_pdf_is_rejected():
    with pytest.raises(PdfError) as info:
        extract_pages(b"%PDF-1.4\nthis is garbage", max_pages=10)
    assert info.value.code == "invalid_pdf"


def test_too_many_pages_is_rejected():
    with pytest.raises(PdfError) as info:
        extract_pages(make_pdf(["a", "b", "c"]), max_pages=2)
    assert info.value.code == "too_many_pages"
