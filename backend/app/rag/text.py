"""Small text helpers shared by PDF reading and chunking."""

import re

# Control characters (except tab, newline and carriage return) are never real text.
# They show up as junk in some PDFs, for example in place of bullet symbols.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def strip_control_chars(text: str) -> str:
    return _CONTROL_CHARS.sub("", text)
