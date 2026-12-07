
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.observability.metrics import inference_metrics


@pytest.fixture
def client():
    inference_metrics.reset()

    with TestClient(app) as test_client:
        yield test_client

    inference_metrics.reset()


def test_metrics_endpoint_returns_zero_values_initially(client):
    response = client.get("/api/v1/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["total_requests"] == 0
    assert data["successful_requests"] == 0
    assert data["failed_requests"] == 0
    assert data["fallback_requests"] == 0
    assert data["total_input_tokens"] == 0
    assert data["total_output_tokens"] == 0
    assert data["average_execution_duration_ms"] == 0
    assert data["success_rate"] == 0


def test_metrics_endpoint_returns_recorded_metrics(client):
    inference_metrics.record_success(
        input_tokens=100,
        output_tokens=200,
        execution_duration_ms=250.0,
        fallback_used=True,
    )
    inference_metrics.record_failure()

    response = client.get("/api/v1/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["total_requests"] == 2
    assert data["successful_requests"] == 1
    assert data["failed_requests"] == 1
    assert data["fallback_requests"] == 1
    assert data["total_input_tokens"] == 100
    assert data["total_output_tokens"] == 200
    assert data["average_execution_duration_ms"] == 250.0
    assert data["success_rate"] == 0.5
