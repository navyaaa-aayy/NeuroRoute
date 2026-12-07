
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_analyze_endpoint():
    response = client.post(
        "/api/v1/analyze",
        json={
            "prompt": "Compare two database architectures.",
            "task_type": "reasoning",
            "quality_level": "balanced",
            "max_latency_ms": 10000,
            "max_cost_usd": 0.05,
            "require_verification": True,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "complexity_score" in data
    assert "complexity_level" in data
    assert "signals" in data


def test_analyze_endpoint_rejects_empty_prompt():
    response = client.post(
        "/api/v1/analyze",
        json={"prompt": ""},
    )

    assert response.status_code == 422
