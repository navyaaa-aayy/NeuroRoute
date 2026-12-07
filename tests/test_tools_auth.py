
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.api.routes.tools import verify_tool_api_key
from backend.core.config import settings
from backend.main import app
from backend.tools.tool_manager import get_tool_execution_service


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "TOOL_API_KEY", "test-secret-key")

    fake_service = SimpleNamespace(
        execute=lambda tool_name, arguments: SimpleNamespace(
            success=True,
            tool_name=tool_name,
            output="Execution successful",
            error=None,
            error_type=None,
            execution_time_ms=10.0,
        )
    )

    app.dependency_overrides[get_tool_execution_service] = (
        lambda: fake_service
    )

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_missing_api_key_is_rejected(client):
    response = client.post(
        "/api/v1/tools/execute",
        json={
            "tool_name": "python_executor",
            "arguments": {"code": "print('hello')"},
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key."


def test_invalid_api_key_is_rejected(client):
    response = client.post(
        "/api/v1/tools/execute",
        headers={"X-API-Key": "wrong-key"},
        json={
            "tool_name": "python_executor",
            "arguments": {"code": "print('hello')"},
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key."


def test_valid_api_key_allows_tool_execution(client):
    response = client.post(
        "/api/v1/tools/execute",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "tool_name": "python_executor",
            "arguments": {"code": "print('hello')"},
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["tool_name"] == "python_executor"
    assert data["output"] == "Execution successful"


def test_unconfigured_api_key_rejects_requests(client, monkeypatch):
    monkeypatch.setattr(settings, "TOOL_API_KEY", "")

    response = client.post(
        "/api/v1/tools/execute",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "tool_name": "python_executor",
            "arguments": {"code": "print('hello')"},
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Tool execution authentication is not configured."
    )
