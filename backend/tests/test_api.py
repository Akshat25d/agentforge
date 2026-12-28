import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.llm import get_llm
from app.config import Settings
from app.main import create_app
from app.middleware import register_middleware
from app.models.base import LLMError, LLMProvider, LLMResponse
from app.models.fake import FakeProvider
from app.request_context import get_request_id


class BrokenProvider(LLMProvider):
    name = "broken"

    def __init__(self, error: Exception) -> None:
        super().__init__("broken-model")
        self.error = error

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        raise self.error


def make_client(provider: LLMProvider | None = None) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_llm] = lambda: provider or FakeProvider(reply="pong")
    return TestClient(app, raise_server_exceptions=False)


def test_health_has_request_id_header():
    response = make_client().get("/health")
    assert response.status_code == 200
    assert len(response.headers["x-request-id"]) >= 8


def test_valid_incoming_request_id_is_kept():
    response = make_client().get("/health", headers={"X-Request-ID": "my-trace-id-001"})
    assert response.headers["x-request-id"] == "my-trace-id-001"


def test_suspicious_incoming_request_id_is_replaced():
    response = make_client().get("/health", headers={"X-Request-ID": "bad id\twith spaces!"})
    assert response.headers["x-request-id"] != "bad id\twith spaces!"


def test_request_id_is_available_inside_route_code():
    app = FastAPI()
    register_middleware(app)

    @app.get("/whoami")
    def whoami() -> dict:
        return {"id": get_request_id()}

    response = TestClient(app).get("/whoami")
    assert response.json()["id"] == response.headers["x-request-id"]


def test_ping_returns_model_answer():
    provider = FakeProvider(reply="pong")
    response = make_client(provider).post("/llm/ping", json={"prompt": "are you there?"})
    assert response.status_code == 200
    assert response.json()["text"] == "pong"
    assert response.json()["provider"] == "fake"
    assert provider.prompts == ["are you there?"]


def test_ping_works_without_a_body():
    assert make_client().post("/llm/ping").status_code == 200


def test_ping_rejects_empty_prompt_without_echoing_it():
    response = make_client().post("/llm/ping", json={"prompt": ""})
    body = response.json()["error"]
    assert response.status_code == 422
    assert body["code"] == "validation_error"
    assert body["details"][0]["field"] == "body.prompt"
    assert "input" not in body["details"][0]


def test_temporary_model_failure_gives_503_and_hides_details():
    provider = BrokenProvider(LLMError("rate limited, key gsk_SECRETSECRET123", retryable=True))
    response = make_client(provider).post("/llm/ping")
    body = response.json()["error"]
    assert response.status_code == 503
    assert body["code"] == "llm_unavailable"
    assert "SECRET" not in response.text
    assert body["request_id"] == response.headers["x-request-id"]


def test_permanent_model_failure_gives_502():
    provider = BrokenProvider(LLMError("bad key", retryable=False))
    response = make_client(provider).post("/llm/ping")
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_error"


def test_unexpected_crash_gives_safe_500():
    response = make_client(BrokenProvider(RuntimeError("kaboom internal detail"))).post("/llm/ping")
    body = response.json()["error"]
    assert response.status_code == 500
    assert body["code"] == "internal_error"
    assert "kaboom" not in response.text
    assert body["request_id"] == response.headers["x-request-id"]


def test_unknown_route_uses_the_same_error_shape():
    response = make_client().get("/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(("env", "expected"), [("local", 200), ("production", 404)])
def test_diagnostic_route_is_hidden_in_production(env, expected):
    app = create_app(Settings(_env_file=None, app_env=env))
    app.dependency_overrides[get_llm] = lambda: FakeProvider()
    response = TestClient(app, raise_server_exceptions=False).post("/llm/ping")
    assert response.status_code == expected
