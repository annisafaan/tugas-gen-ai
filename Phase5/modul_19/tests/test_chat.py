# 19.9 Running and Testing (tests/test_chat.py)
# Run: pytest tests/ -v
from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_health():
    with TestClient(app) as c:
        response = c.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] in ("ok", "degraded")


def test_chat_missing_auth():
    with TestClient(app) as c:
        response = c.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
        assert response.status_code in (401, 403)  # missing X-API-Key header


def test_chat_invalid_model():
    with TestClient(app) as c:
        response = c.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
        )
        assert response.status_code == 422  # pydantic validation error
