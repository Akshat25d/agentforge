"""Logging setup: one consistent format, request IDs, and secrets hidden.

Local development: readable lines.   LOG_JSON=true: one JSON object per line.
Rule for the whole project: never log prompts, documents or personal data.
"""

import json
import logging
import re
import sys
from collections.abc import Iterable
from datetime import UTC, datetime

from app.request_context import request_id_var

PLAIN_FORMAT = "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"

# Fields every log record already has. Anything else was added with `extra=` and is kept.
_STANDARD_FIELDS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
    "request_id",
    "taskName",
}

# Best-effort patterns for keys that might leak by accident.
_SECRET_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),  # Groq keys
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),  # Google keys
]


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Replace known secret values and key-like patterns with [REDACTED]."""
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


class RequestIdFilter(logging.Filter):
    """Adds the current request ID to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or "-"
        return True


class PlainFormatter(logging.Formatter):
    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__(PLAIN_FORMAT)
        self._secrets = tuple(secrets)

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        extras = [f"{k}={v}" for k, v in record.__dict__.items() if k not in _STANDARD_FIELDS]
        if extras:
            line += "  " + " ".join(extras)
        return redact(line, self._secrets)


class JsonFormatter(logging.Formatter):
    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(secrets)

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_FIELDS:
                data[key] = value
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return redact(json.dumps(data, default=str), self._secrets)


def setup_logging(
    level: str = "INFO",
    json_logs: bool = False,
    secrets: Iterable[str] = (),
) -> None:
    """Safe to call more than once. Only replaces the handler this function added."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_agentforge", False):
            root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler._agentforge = True  # type: ignore[attr-defined]
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JsonFormatter(secrets) if json_logs else PlainFormatter(secrets))
    root.addHandler(handler)
    root.setLevel(level.upper())

    # These libraries can print URLs and details we don't want in logs.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # We log every request ourselves (with the request ID), so skip uvicorn's duplicate line.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
