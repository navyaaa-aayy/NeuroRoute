
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.api.routes.tools import tool_rate_limiter
from backend.core.config import settings
from backend.main import app
from backend.tools.tool_manager import get_tool_execution_service


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "TOOL_API_KEY", "test-secret-key")
    tool_rate_limiter.reset()

    fake_service = SimpleNamespace(
        execute=lambda tool_name, arguments: SimpleNamespace(
            success=True,
            tool_name=tool_name,
            output="Execution successful",
            error=None,
            error_type=None,
            execution_time_ms=5.0,
        )
    )

    app.dependency_overrides[get_tool_execution_service] = (
        lambda: fake_service
    )

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    tool_rate_limiter.reset()


def send_tool_request(client, api_key="test-secret-key"):
    headers = {}

    if api_key is not None:
        headers["X-API-Key"] = api_key

    return client.post(
        "/api/v1/tools/execute",
        headers=headers,
        json={
            "tool_name": "python_executor",
            "arguments": {"code": "print('hello')"},
        },
    )


def test_requests_within_rate_limit_succeed(client):
    for _ in range(3):
        response = send_tool_request(client)
        assert response.status_code == 200


def test_requests_exceeding_rate_limit_return_429(client):
    tool_rate_limiter.max_requests = 2

    try:
        assert send_tool_request(client).status_code == 200
        assert send_tool_request(client).status_code == 200

        response = send_tool_request(client)

        assert response.status_code == 429
        assert response.json()["detail"] == (
            "Tool execution rate limit exceeded. Try again later."
        )
        assert response.headers["Retry-After"] == "60"
    finally:
        tool_rate_limiter.max_requests = 30


def test_invalid_api_key_does_not_consume_rate_limit(client):
    response = send_tool_request(client, api_key="wrong-key")

    assert response.status_code == 401
    assert tool_rate_limiter.remaining_requests("testclient") == 30


def test_different_clients_have_independent_rate_limits(client):
    tool_rate_limiter.max_requests = 1

    try:
        assert tool_rate_limiter.is_allowed("192.0.2.10") is True
        assert tool_rate_limiter.is_allowed("192.0.2.11") is True

        assert tool_rate_limiter.is_allowed("192.0.2.10") is False
        assert tool_rate_limiter.is_allowed("192.0.2.11") is False
    finally:
        tool_rate_limiter.max_requests = 30
