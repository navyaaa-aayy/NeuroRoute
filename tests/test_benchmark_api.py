
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api.routes import benchmark
from backend.benchmarking.models import (
    BenchmarkResult,
    BenchmarkSummary,
)
from backend.core.config import settings
from backend.database import Base, get_db
from backend.database.models import BenchmarkResultRecord, BenchmarkRun
from backend.database.repository import DatabaseRepository
from backend.main import app


def build_benchmark_summary():
    result = BenchmarkResult(
        case_id="case-1",
        model_id="balanced-local",
        provider="ollama",
        success=True,
        execution_duration_ms=120.0,
        input_tokens=10,
        output_tokens=20,
        tokens_per_second=166.67,
        estimated_cost_usd=0.0,
        quality_score=0.9,
    )

    return BenchmarkSummary(
        total_cases=1,
        successful_cases=1,
        failed_cases=0,
        average_latency_ms=120.0,
        total_tokens_per_second=166.67,
        total_estimated_cost_usd=0.0,
        average_quality_score=0.9,
        results=(result,),
    )


def build_failed_benchmark_summary():
    result = BenchmarkResult(
        case_id="case-failed",
        model_id="balanced-local",
        provider="ollama",
        success=False,
        execution_duration_ms=50.0,
        input_tokens=0,
        output_tokens=0,
        tokens_per_second=0.0,
        estimated_cost_usd=0.0,
        quality_score=None,
        error="Inference execution failed.",
    )

    return BenchmarkSummary(
        total_cases=1,
        successful_cases=0,
        failed_cases=1,
        average_latency_ms=50.0,
        total_tokens_per_second=0.0,
        total_estimated_cost_usd=0.0,
        average_quality_score=None,
        results=(result,),
    )


@pytest.fixture
def benchmark_api_client(monkeypatch):
    monkeypatch.setattr(
        settings,
        "TOOL_API_KEY",
        "benchmark-test-key",
    )

    benchmark.benchmark_rate_limiter.reset()

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    test_session_factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    def override_get_db():
        db = test_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    mock_service = AsyncMock()
    mock_service.benchmark_cases = AsyncMock(
        return_value=build_benchmark_summary()
    )

    monkeypatch.setattr(
        benchmark,
        "benchmark_service",
        mock_service,
    )

    try:
        with TestClient(
            app,
            raise_server_exceptions=False,
        ) as test_client:
            yield test_client, mock_service, test_session_factory
    finally:
        app.dependency_overrides.pop(get_db, None)
        benchmark.benchmark_rate_limiter.reset()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def valid_benchmark_payload():
    return {
        "cases": [
            {
                "case_id": "case-1",
                "prompt": "Explain what an API is.",
                "expected_answer": (
                    "An API is an interface that allows "
                    "software systems to communicate."
                ),
                "category": "general",
            }
        ],
        "model_ids": ["balanced-local"],
        "quality_level": "balanced",
    }


def get_saved_runs(session_factory):
    with session_factory() as db:
        return list(
            db.scalars(
                select(BenchmarkRun).order_by(BenchmarkRun.id)
            ).all()
        )


def get_saved_results(session_factory):
    with session_factory() as db:
        return list(
            db.scalars(
                select(BenchmarkResultRecord).order_by(
                    BenchmarkResultRecord.id
                )
            ).all()
        )


def test_benchmark_api_returns_successful_results(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"

    assert data["summary"]["total_cases"] == 1
    assert data["summary"]["successful_cases"] == 1
    assert data["summary"]["failed_cases"] == 0
    assert data["summary"]["average_latency_ms"] == 120.0
    assert data["summary"]["average_quality_score"] == 0.9

    assert len(data["results"]) == 1

    result = data["results"][0]

    assert result["case_id"] == "case-1"
    assert result["model_id"] == "balanced-local"
    assert result["provider"] == "ollama"
    assert result["success"] is True
    assert result["input_tokens"] == 10
    assert result["output_tokens"] == 20
    assert result["quality_score"] == 0.9

    assert data["benchmark_run_id"] is not None
    assert data["history_persisted"] is True

    mock_service.benchmark_cases.assert_awaited_once()


@pytest.mark.parametrize(
    "quality_level",
    ["economy", "balanced", "premium"],
)
def test_benchmark_api_passes_and_persists_quality_level(
    benchmark_api_client,
    quality_level,
):
    client, mock_service, session_factory = benchmark_api_client

    payload = valid_benchmark_payload()
    payload["quality_level"] = quality_level

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=payload,
    )

    assert response.status_code == 200

    mock_service.benchmark_cases.assert_awaited_once()

    call_kwargs = mock_service.benchmark_cases.await_args.kwargs

    assert call_kwargs["quality_level"].value == quality_level

    runs = get_saved_runs(session_factory)

    assert len(runs) == 1
    assert runs[0].quality_level == quality_level


def test_benchmark_api_rejects_missing_api_key(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    response = client.post(
        "/api/v1/benchmark/run",
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 401
    mock_service.benchmark_cases.assert_not_awaited()


def test_benchmark_api_rejects_invalid_api_key(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "incorrect-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 401
    mock_service.benchmark_cases.assert_not_awaited()


def test_benchmark_api_rejects_unconfigured_api_key(
    benchmark_api_client,
    monkeypatch,
):
    client, mock_service, _ = benchmark_api_client

    monkeypatch.setattr(settings, "TOOL_API_KEY", None)

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 503
    mock_service.benchmark_cases.assert_not_awaited()


def test_benchmark_api_rejects_duplicate_case_ids(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    payload = valid_benchmark_payload()
    payload["cases"].append({
        "case_id": "case-1",
        "prompt": "Another benchmark prompt.",
    })

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=payload,
    )

    assert response.status_code == 422
    mock_service.benchmark_cases.assert_not_awaited()


def test_benchmark_api_rejects_empty_prompt(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    payload = valid_benchmark_payload()
    payload["cases"][0]["prompt"] = "   "

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=payload,
    )

    assert response.status_code == 422
    mock_service.benchmark_cases.assert_not_awaited()


def test_benchmark_api_rejects_duplicate_model_ids(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    payload = valid_benchmark_payload()
    payload["model_ids"] = [
        "balanced-local",
        "balanced-local",
    ]

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=payload,
    )

    assert response.status_code == 422
    mock_service.benchmark_cases.assert_not_awaited()


def test_benchmark_api_rejects_unknown_model(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    mock_service.benchmark_cases.side_effect = ValueError(
        "Unknown benchmark model: internal-sensitive-detail"
    )

    payload = valid_benchmark_payload()
    payload["model_ids"] = ["unknown-model"]

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=payload,
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid benchmark request."
    assert "internal-sensitive-detail" not in response.text


def test_benchmark_api_handles_unexpected_service_error(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    mock_service.benchmark_cases.side_effect = RuntimeError(
        "Unexpected benchmark failure"
    )

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Benchmark execution failed unexpectedly."
    )


def test_benchmark_api_does_not_expose_unexpected_exception_details(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    mock_service.benchmark_cases.side_effect = RuntimeError(
        "Sensitive provider configuration detail"
    )

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Benchmark execution failed unexpectedly."
    )
    assert "Sensitive provider configuration detail" not in response.text


def test_benchmark_api_enforces_rate_limit(
    benchmark_api_client,
):
    client, mock_service, _ = benchmark_api_client

    headers = {"X-API-Key": "benchmark-test-key"}
    payload = valid_benchmark_payload()

    for _ in range(5):
        response = client.post(
            "/api/v1/benchmark/run",
            headers=headers,
            json=payload,
        )

        assert response.status_code == 200

    response = client.post(
        "/api/v1/benchmark/run",
        headers=headers,
        json=payload,
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "60"
    assert mock_service.benchmark_cases.await_count == 5


# Benchmark database persistence tests


def test_benchmark_run_and_results_are_persisted(
    benchmark_api_client,
):
    client, _, session_factory = benchmark_api_client

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    runs = get_saved_runs(session_factory)
    results = get_saved_results(session_factory)

    assert len(runs) == 1
    assert len(results) == 1

    run = runs[0]
    result = results[0]

    assert run.id == data["benchmark_run_id"]
    assert run.status == "completed"
    assert run.quality_level == "balanced"
    assert run.total_cases == 1
    assert run.successful_cases == 1
    assert run.failed_cases == 0
    assert run.average_latency_ms == 120.0
    assert run.total_estimated_cost_usd == 0.0

    assert result.benchmark_run_id == run.id
    assert result.case_id == "case-1"
    assert result.model_id == "balanced-local"
    assert result.provider == "ollama"
    assert result.success is True
    assert result.input_tokens == 10
    assert result.output_tokens == 20
    assert result.quality_score == 0.9


def test_failed_benchmark_results_are_persisted(
    benchmark_api_client,
):
    client, mock_service, session_factory = benchmark_api_client

    mock_service.benchmark_cases.return_value = (
        build_failed_benchmark_summary()
    )

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["summary"]["total_cases"] == 1
    assert data["summary"]["successful_cases"] == 0
    assert data["summary"]["failed_cases"] == 1
    assert data["results"][0]["success"] is False

    runs = get_saved_runs(session_factory)
    results = get_saved_results(session_factory)

    assert len(runs) == 1
    assert len(results) == 1

    assert runs[0].failed_cases == 1
    assert runs[0].successful_cases == 0

    assert results[0].success is False
    assert results[0].error == "Inference execution failed."
    assert results[0].case_id == "case-failed"


def test_benchmark_history_can_be_retrieved_after_execution(
    benchmark_api_client,
):
    client, _, session_factory = benchmark_api_client

    run_response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert run_response.status_code == 200

    run_id = run_response.json()["benchmark_run_id"]

    history_response = client.get(
        "/api/v1/history/benchmarks",
        headers={"X-API-Key": "benchmark-test-key"},
    )

    assert history_response.status_code == 200

    history_data = history_response.json()

    assert history_data["total_returned"] == 1
    assert len(history_data["runs"]) == 1
    assert history_data["runs"][0]["id"] == run_id
    assert len(history_data["runs"][0]["results"]) == 1

    detail_response = client.get(
        f"/api/v1/history/benchmarks/{run_id}",
        headers={"X-API-Key": "benchmark-test-key"},
    )

    assert detail_response.status_code == 200

    detail = detail_response.json()

    assert detail["id"] == run_id
    assert len(detail["results"]) == 1
    assert detail["results"][0]["case_id"] == "case-1"

    assert len(get_saved_runs(session_factory)) == 1


def test_database_failure_does_not_break_benchmark_execution(
    benchmark_api_client,
    monkeypatch,
):
    client, _, session_factory = benchmark_api_client

    def fail_persistence(*args, **kwargs):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        DatabaseRepository,
        "create_benchmark_run",
        fail_persistence,
    )

    response = client.post(
        "/api/v1/benchmark/run",
        headers={"X-API-Key": "benchmark-test-key"},
        json=valid_benchmark_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["history_persisted"] is False
    assert data["benchmark_run_id"] is None
    assert len(data["results"]) == 1

    assert get_saved_runs(session_factory) == []
    assert get_saved_results(session_factory) == []
