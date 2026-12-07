
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api.routes.tools import verify_tool_api_key
from backend.benchmarking.models import (
    BenchmarkResult,
    BenchmarkSummary,
)
from backend.database import Base, DatabaseRepository, get_db
from backend.main import app


@pytest.fixture
def db_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    yield factory

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def client(db_session_factory):
    def override_get_db():
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[verify_tool_api_key] = lambda: None

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def create_inference_record(
    db_session_factory,
    *,
    selected_model="balanced-local",
):
    with db_session_factory() as db:
        return DatabaseRepository.create_inference_record(
            db,
            prompt="Explain artificial intelligence.",
            answer="Artificial intelligence enables machines to perform tasks.",
            selected_model=selected_model,
            provider="ollama",
            quality_level="balanced",
            success=True,
            execution_duration_ms=125.5,
            input_tokens=20,
            output_tokens=30,
            fallback_used=False,
        )


def create_benchmark_run(db_session_factory):
    result = BenchmarkResult(
        case_id="case-001",
        model_id="balanced-local",
        provider="ollama",
        success=True,
        execution_duration_ms=120.5,
        input_tokens=20,
        output_tokens=40,
        tokens_per_second=331.95,
        estimated_cost_usd=0.001,
        quality_score=0.95,
        error=None,
    )

    summary = BenchmarkSummary(
        total_cases=1,
        successful_cases=1,
        failed_cases=0,
        average_latency_ms=120.5,
        total_tokens_per_second=331.95,
        total_estimated_cost_usd=0.001,
        average_quality_score=0.95,
        results=(result,),
    )

    with db_session_factory() as db:
        return DatabaseRepository.create_benchmark_run(
            db,
            summary=summary,
            quality_level="balanced",
        )


def test_list_inference_history_returns_empty_list(client):
    response = client.get("/api/v1/history/inferences")

    assert response.status_code == 200

    data = response.json()

    assert data["total_returned"] == 0
    assert data["records"] == []


def test_list_inference_history_returns_records(
    client,
    db_session_factory,
):
    create_inference_record(db_session_factory)

    response = client.get("/api/v1/history/inferences")

    assert response.status_code == 200

    data = response.json()

    assert data["total_returned"] == 1
    assert len(data["records"]) == 1
    assert data["records"][0]["selected_model"] == "balanced-local"
    assert data["records"][0]["provider"] == "ollama"
    assert data["records"][0]["success"] is True


def test_list_inference_history_filters_by_model(
    client,
    db_session_factory,
):
    create_inference_record(
        db_session_factory,
        selected_model="balanced-local",
    )
    create_inference_record(
        db_session_factory,
        selected_model="advanced-openai",
    )

    response = client.get(
        "/api/v1/history/inferences",
        params={"model_id": "advanced-openai"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_returned"] == 1
    assert data["records"][0]["selected_model"] == "advanced-openai"


def test_get_inference_history_returns_record(
    client,
    db_session_factory,
):
    record = create_inference_record(db_session_factory)

    response = client.get(
        f"/api/v1/history/inferences/{record.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == record.id
    assert data["prompt"] == "Explain artificial intelligence."
    assert data["answer"] is not None
    assert data["selected_model"] == "balanced-local"


def test_get_inference_history_returns_404_for_missing_record(client):
    response = client.get("/api/v1/history/inferences/99999")

    assert response.status_code == 404


def test_list_benchmark_history_returns_empty_list(client):
    response = client.get("/api/v1/history/benchmarks")

    assert response.status_code == 200

    data = response.json()

    assert data["total_returned"] == 0
    assert data["runs"] == []


def test_list_benchmark_history_returns_runs(
    client,
    db_session_factory,
):
    create_benchmark_run(db_session_factory)

    response = client.get("/api/v1/history/benchmarks")

    assert response.status_code == 200

    data = response.json()

    assert data["total_returned"] == 1
    assert len(data["runs"]) == 1
    assert data["runs"][0]["total_cases"] == 1
    assert data["runs"][0]["successful_cases"] == 1
    assert len(data["runs"][0]["results"]) == 1


def test_get_benchmark_history_returns_run_and_results(
    client,
    db_session_factory,
):
    run = create_benchmark_run(db_session_factory)

    response = client.get(
        f"/api/v1/history/benchmarks/{run.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == run.id
    assert data["status"] == "completed"
    assert data["quality_level"] == "balanced"
    assert len(data["results"]) == 1

    result = data["results"][0]

    assert result["case_id"] == "case-001"
    assert result["model_id"] == "balanced-local"
    assert result["success"] is True


def test_get_benchmark_history_returns_404_for_missing_run(client):
    response = client.get("/api/v1/history/benchmarks/99999")

    assert response.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 501},
        {"offset": -1},
    ],
)
def test_inference_history_rejects_invalid_pagination(
    client,
    params,
):
    response = client.get(
        "/api/v1/history/inferences",
        params=params,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 501},
        {"offset": -1},
    ],
)
def test_benchmark_history_rejects_invalid_pagination(
    client,
    params,
):
    response = client.get(
        "/api/v1/history/benchmarks",
        params=params,
    )

    assert response.status_code == 422
