import json
import logging

from app.logging_config import JsonFormatter, PlainFormatter, redact, setup_logging


def make_record(message: str, **extra) -> logging.LogRecord:
    record = logging.LogRecord("app.test", logging.INFO, "file.py", 1, message, (), None)
    record.request_id = "req-12345678"
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_redact_hides_known_secret_values():
    assert redact("key is s3cr3t-value here", ["s3cr3t-value"]) == "key is [REDACTED] here"


def test_redact_ignores_empty_or_tiny_secrets():
    assert redact("a normal sentence", ["", "ab"]) == "a normal sentence"


def test_redact_hides_key_like_patterns():
    text = "Authorization: Bearer abc.def-123 and gsk_ABCDEFGHIJ1234567890 and AIza" + "x" * 30
    result = redact(text)
    assert "abc.def-123" not in result
    assert "gsk_ABCDEFGHIJ" not in result
    assert "AIzaxxxx" not in result


def test_json_formatter_outputs_valid_json_with_extra_fields():
    line = JsonFormatter().format(make_record("hello", method="GET", duration_ms=12))
    data = json.loads(line)
    assert data["message"] == "hello"
    assert data["level"] == "INFO"
    assert data["request_id"] == "req-12345678"
    assert data["method"] == "GET"
    assert data["duration_ms"] == 12


def test_formatters_hide_secrets_in_messages():
    record = make_record("calling with token topsecret123")
    assert "topsecret123" not in JsonFormatter(["topsecret123"]).format(record)
    assert "topsecret123" not in PlainFormatter(["topsecret123"]).format(record)


def test_plain_formatter_shows_request_id():
    assert "[req-12345678]" in PlainFormatter().format(make_record("hello"))


def test_plain_formatter_shows_extra_fields():
    line = PlainFormatter().format(make_record("request finished", method="GET", status_code=200))
    assert "method=GET" in line
    assert "status_code=200" in line


def test_setup_logging_is_repeatable_and_keeps_other_handlers():
    root = logging.getLogger()
    other = logging.NullHandler()
    root.addHandler(other)
    try:
        setup_logging("INFO")
        setup_logging("INFO")
        ours = [h for h in root.handlers if getattr(h, "_agentforge", False)]
        assert len(ours) == 1
        assert other in root.handlers
    finally:
        root.removeHandler(other)
