from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_ping_returns_supplied_message() -> None:
    response = client.get("/api/v1/system/ping", params={"message": "hello"})
    assert response.status_code == 200
    assert response.json() == {"status": "success", "message": "hello"}
    assert "X-Request-ID" in response.headers


def test_ping_preserves_valid_request_id_header() -> None:
    response = client.get(
        "/api/v1/system/ping",
        params={"message": "hello"},
        headers={"X-Request-ID": "abc-123"},
    )
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "abc-123"


def test_ping_missing_message_returns_structured_validation_error() -> None:
    response = client.get("/api/v1/system/ping")
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert "message" in body["error"]["message"]
    assert "X-Request-ID" in response.headers


def test_ping_empty_message_is_rejected() -> None:
    response = client.get("/api/v1/system/ping", params={"message": ""})
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"