"""Reads a PDF and returns its text page by page."""

import io

from pypdf import PdfReader

from app.rag.text import strip_control_chars


class PdfError(Exception):
    """The PDF cannot be used. `code` and `message` are safe to show to the caller."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def clean_text(text: str) -> str:
    """Remove junk control characters (Postgres cannot store NUL) and unify line endings."""
    text = strip_control_chars(text).replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def extract_pages(data: bytes, max_pages: int) -> list[str]:
    """Return one cleaned text string per page. Raises PdfError for unusable files."""
    if b"%PDF-" not in data[:1024]:
        raise PdfError("invalid_pdf", "This file is not a PDF.")

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfError("pdf_encrypted", "This PDF is password protected.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise PdfError("invalid_pdf", "This PDF has no pages.")
        if page_count > max_pages:
            raise PdfError(
                "too_many_pages", f"This PDF has too many pages. The limit is {max_pages}."
            )
        return [clean_text(page.extract_text() or "") for page in reader.pages]
    except PdfError:
        raise
    except Exception as error:  # pypdf raises many different error types
        raise PdfError("invalid_pdf", "This PDF could not be read. It may be damaged.") from error
