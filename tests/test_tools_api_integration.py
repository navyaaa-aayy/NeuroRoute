
import pytest
from fastapi.testclient import TestClient

from backend.api.routes.tools import tool_rate_limiter
from backend.core.config import settings
from backend.main import app
from backend.tools.python_executor import PythonExecutor
from backend.tools.tool_manager import (
    get_tool_execution_service,
    get_tool_registry,
)


@pytest.fixture
def live_tool_api_client(monkeypatch):
    monkeypatch.setattr(
        settings,
        "TOOL_API_KEY",
        "integration-test-key",
    )

    if not PythonExecutor().is_available():
        pytest.skip("Docker CLI is unavailable.")

    get_tool_execution_service.cache_clear()
    get_tool_registry.cache_clear()
    tool_rate_limiter.reset()

    try:
        with TestClient(
            app,
            raise_server_exceptions=False,
        ) as test_client:
            yield test_client
    finally:
        get_tool_execution_service.cache_clear()
        get_tool_registry.cache_clear()
        tool_rate_limiter.reset()


def test_api_executes_python_through_real_docker_executor(
    live_tool_api_client,
):
    response = live_tool_api_client.post(
        "/api/v1/tools/execute",
        headers={"X-API-Key": "integration-test-key"},
        json={
            "tool_name": "python_executor",
            "arguments": {
                "code": "print(20 + 22)",
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["tool_name"] == "python_executor"
    assert data["output"]["success"] is True
    assert data["output"]["output"].strip() == "42"
    assert data["execution_time_ms"] > 0


def test_api_returns_structured_python_execution_error(
    live_tool_api_client,
):
    response = live_tool_api_client.post(
        "/api/v1/tools/execute",
        headers={"X-API-Key": "integration-test-key"},
        json={
            "tool_name": "python_executor",
            "arguments": {
                "code": "raise ValueError('API integration failure')",
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["output"]["success"] is False
    assert "ValueError" in data["output"]["error"]
