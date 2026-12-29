import pytest

from app.models.base import LLMError, LLMProvider, LLMResponse
from app.models.resilience import FallbackProvider, RetryingProvider


class ScriptedProvider(LLMProvider):
    """Plays back a list of outcomes: an exception is raised, a string is returned."""

    def __init__(self, name: str, outcomes: list) -> None:
        super().__init__(model=f"{name}-model")
        self.name = name
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return LLMResponse(text=outcome, provider=self.name, model=self.model)


def temporary() -> LLMError:
    return LLMError("rate limited", retryable=True)


def permanent() -> LLMError:
    return LLMError("bad key", retryable=False)


def test_retry_recovers_after_temporary_errors():
    inner = ScriptedProvider("p", [temporary(), temporary(), "ok"])
    sleeps: list[float] = []
    provider = RetryingProvider(inner, max_retries=2, base_delay=1.0, jitter=0, sleep=sleeps.append)

    assert provider.generate("hi").text == "ok"
    assert inner.calls == 3
    assert sleeps == [1.0, 2.0]  # waits double each time


def test_retry_gives_up_after_max_retries():
    inner = ScriptedProvider("p", [temporary(), temporary(), temporary()])
    provider = RetryingProvider(inner, max_retries=2, jitter=0, sleep=lambda seconds: None)

    with pytest.raises(LLMError):
        provider.generate("hi")
    assert inner.calls == 3


def test_permanent_error_is_not_retried():
    inner = ScriptedProvider("p", [permanent(), "never used"])
    sleeps: list[float] = []
    provider = RetryingProvider(inner, sleep=sleeps.append)

    with pytest.raises(LLMError):
        provider.generate("hi")
    assert inner.calls == 1
    assert sleeps == []


def test_retry_wrapper_keeps_name_and_model():
    provider = RetryingProvider(ScriptedProvider("groq", ["x"]))
    assert (provider.name, provider.model) == ("groq", "groq-model")


def test_fallback_uses_backup_when_main_fails():
    main = ScriptedProvider("main", [permanent()])
    backup = ScriptedProvider("backup", ["from backup"])
    result = FallbackProvider([main, backup]).generate("hi")

    assert result.text == "from backup"
    assert result.provider == "backup"  # the answer says who really replied


def test_fallback_does_not_call_backup_when_main_works():
    main = ScriptedProvider("main", ["from main"])
    backup = ScriptedProvider("backup", ["unused"])

    assert FallbackProvider([main, backup]).generate("hi").provider == "main"
    assert backup.calls == 0


def test_fallback_reports_every_failure_when_all_fail():
    main = ScriptedProvider("main", [permanent()])
    backup = ScriptedProvider("backup", [temporary()])

    with pytest.raises(LLMError) as info:
        FallbackProvider([main, backup]).generate("hi")
    message = str(info.value)
    assert "main" in message
    assert "backup" in message
