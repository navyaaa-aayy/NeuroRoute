
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.benchmarking.models import (
    BenchmarkResult,
    BenchmarkSummary,
)
from backend.database.base import Base
from backend.database.models import (
    BenchmarkResultRecord,
    BenchmarkRun,
    InferenceRecord,
)
from backend.database.repository import DatabaseRepository


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    session = TestingSessionLocal()

    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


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
        estimated_cost_usd=0.001,
        quality_score=0.9,
    )

    return BenchmarkSummary(
        total_cases=1,
        successful_cases=1,
        failed_cases=0,
        average_latency_ms=120.0,
        total_tokens_per_second=166.67,
        total_estimated_cost_usd=0.001,
        average_quality_score=0.9,
        results=(result,),
    )


def test_database_tables_are_registered():
    expected_tables = {
        "inference_records",
        "benchmark_runs",
        "benchmark_result_records",
    }

    assert expected_tables.issubset(Base.metadata.tables.keys())


def test_create_inference_record(db_session):
    record = DatabaseRepository.create_inference_record(
        db_session,
        prompt="Explain APIs.",
        answer="APIs allow software systems to communicate.",
        selected_model="balanced-local",
        provider="ollama",
        quality_level="balanced",
        execution_duration_ms=120.0,
        input_tokens=10,
        output_tokens=20,
    )

    assert record.id is not None
    assert record.prompt == "Explain APIs."
    assert record.selected_model == "balanced-local"
    assert record.provider == "ollama"
    assert record.success is True
    assert record.input_tokens == 10
    assert record.output_tokens == 20


def test_get_inference_record(db_session):
    created = DatabaseRepository.create_inference_record(
        db_session,
        prompt="Test prompt",
        selected_model="balanced-local",
    )

    retrieved = DatabaseRepository.get_inference_record(
        db_session,
        created.id,
    )

    assert retrieved is not None
    assert retrieved.id == created.id
    assert retrieved.prompt == "Test prompt"


def test_get_nonexistent_inference_record(db_session):
    result = DatabaseRepository.get_inference_record(
        db_session,
        999,
    )

    assert result is None


def test_list_inference_records(db_session):
    DatabaseRepository.create_inference_record(
        db_session,
        prompt="First prompt",
        selected_model="balanced-local",
    )

    DatabaseRepository.create_inference_record(
        db_session,
        prompt="Second prompt",
        selected_model="advanced-openai",
    )

    records = DatabaseRepository.list_inference_records(db_session)

    assert len(records) == 2


def test_list_inference_records_filters_by_model(db_session):
    DatabaseRepository.create_inference_record(
        db_session,
        prompt="First prompt",
        selected_model="balanced-local",
    )

    DatabaseRepository.create_inference_record(
        db_session,
        prompt="Second prompt",
        selected_model="advanced-openai",
    )

    records = DatabaseRepository.list_inference_records(
        db_session,
        model_id="balanced-local",
    )

    assert len(records) == 1
    assert records[0].selected_model == "balanced-local"


def test_list_inference_records_supports_pagination(db_session):
    for index in range(3):
        DatabaseRepository.create_inference_record(
            db_session,
            prompt=f"Prompt {index}",
            selected_model="balanced-local",
        )

    records = DatabaseRepository.list_inference_records(
        db_session,
        limit=2,
        offset=1,
    )

    assert len(records) == 2


@pytest.mark.parametrize(
    "limit",
    [0, -1, 501, True, 1.5, "10"],
)
def test_list_inference_records_rejects_invalid_limit(
    db_session,
    limit,
):
    with pytest.raises(ValueError):
        DatabaseRepository.list_inference_records(
            db_session,
            limit=limit,
        )


@pytest.mark.parametrize(
    "offset",
    [-1, True, 1.5, "10"],
)
def test_list_inference_records_rejects_invalid_offset(
    db_session,
    offset,
):
    with pytest.raises(ValueError):
        DatabaseRepository.list_inference_records(
            db_session,
            offset=offset,
        )


def test_create_benchmark_run(db_session):
    run = DatabaseRepository.create_benchmark_run(
        db_session,
        summary=build_benchmark_summary(),
        quality_level="balanced",
    )

    assert run.id is not None
    assert run.status == "completed"
    assert run.total_cases == 1
    assert run.successful_cases == 1
    assert run.failed_cases == 0
    assert len(run.results) == 1


def test_create_benchmark_run_rejects_invalid_summary(db_session):
    with pytest.raises(ValueError):
        DatabaseRepository.create_benchmark_run(
            db_session,
            summary="invalid",
        )


def test_create_benchmark_run_rejects_invalid_quality_level(db_session):
    with pytest.raises(ValueError):
        DatabaseRepository.create_benchmark_run(
            db_session,
            summary=build_benchmark_summary(),
            quality_level=" ",
        )


def test_get_benchmark_run_with_results(db_session):
    created = DatabaseRepository.create_benchmark_run(
        db_session,
        summary=build_benchmark_summary(),
    )

    retrieved = DatabaseRepository.get_benchmark_run(
        db_session,
        created.id,
    )

    assert retrieved is not None
    assert retrieved.id == created.id
    assert len(retrieved.results) == 1

    result = retrieved.results[0]

    assert isinstance(result, BenchmarkResultRecord)
    assert result.case_id == "case-1"
    assert result.model_id == "balanced-local"
    assert result.provider == "ollama"
    assert result.success is True


def test_get_nonexistent_benchmark_run(db_session):
    result = DatabaseRepository.get_benchmark_run(
        db_session,
        999,
    )

    assert result is None


def test_list_benchmark_runs(db_session):
    summary = build_benchmark_summary()

    DatabaseRepository.create_benchmark_run(
        db_session,
        summary=summary,
    )

    DatabaseRepository.create_benchmark_run(
        db_session,
        summary=summary,
    )

    runs = DatabaseRepository.list_benchmark_runs(db_session)

    assert len(runs) == 2


def test_list_benchmark_runs_supports_pagination(db_session):
    summary = build_benchmark_summary()

    for _ in range(3):
        DatabaseRepository.create_benchmark_run(
            db_session,
            summary=summary,
        )

    runs = DatabaseRepository.list_benchmark_runs(
        db_session,
        limit=2,
        offset=1,
    )

    assert len(runs) == 2


@pytest.mark.parametrize(
    "limit",
    [0, -1, 501, True, 1.5, "10"],
)
def test_list_benchmark_runs_rejects_invalid_limit(
    db_session,
    limit,
):
    with pytest.raises(ValueError):
        DatabaseRepository.list_benchmark_runs(
            db_session,
            limit=limit,
        )


@pytest.mark.parametrize(
    "offset",
    [-1, True, 1.5, "10"],
)
def test_list_benchmark_runs_rejects_invalid_offset(
    db_session,
    offset,
):
    with pytest.raises(ValueError):
        DatabaseRepository.list_benchmark_runs(
            db_session,
            offset=offset,
        )
