
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.main import app
from backend.api.routes import infer as infer_route
from backend.database import Base, get_db
from backend.database.models import InferenceRecord
from backend.database.repository import DatabaseRepository
from backend.inference.execution_service import (
    InferenceExecutionError,
    InferenceExecutionResult,
    UnsupportedRuntimeModelError,
)
from backend.orchestration.routing_exceptions import NoEligibleModelError


client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_database():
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

    yield test_session_factory

    app.dependency_overrides.pop(get_db, None)

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def make_execution_result(
    fallback_used=False,
    fallback_model=None,
    runtime_model="qwen2.5:1.5b",
    attempts=1,
):
    return InferenceExecutionResult(
        selected_model="balanced-local",
        runtime_model=runtime_model,
        answer=(
            "Artificial intelligence enables computers to perform "
            "tasks that normally require human intelligence."
        ),
        input_tokens=10,
        output_tokens=20,
        total_duration_ms=1500.0,
        load_duration_ms=100.0,
        attempts=attempts,
        fallback_used=fallback_used,
        fallback_model=fallback_model,
    )


def make_retrieval_result(
    accepted=True,
    context="Artificial intelligence uses machine learning.",
    score=0.82,
    documents=None,
):
    return SimpleNamespace(
        documents=documents or [],
        quality=SimpleNamespace(
            accepted=accepted,
            score=score,
        ),
        context=context,
    )


def get_saved_records(session_factory):
    with session_factory() as db:
        return list(
            db.scalars(
                select(InferenceRecord).order_by(InferenceRecord.id)
            ).all()
        )


@pytest.mark.asyncio
async def test_infer_api_success(monkeypatch):
    async def fake_execute(**kwargs):
        return make_execution_result()

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["answer"]
    assert data["routing"]["selected_model"]
    assert data["execution"]["status"] == "completed"
    assert data["execution"]["attempts"] == 1
    assert data["execution"]["total_tokens"] == 30
    assert data["request_id"] == response.headers["X-Request-ID"]


@pytest.mark.asyncio
async def test_infer_api_unsupported_runtime_model(monkeypatch):
    async def fake_execute(**kwargs):
        raise UnsupportedRuntimeModelError(
            "Internal runtime configuration details."
        )

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 503

    data = response.json()["detail"]

    assert data["status"] == "error"
    assert data["error"]["code"] == "RUNTIME_UNAVAILABLE"
    assert data["error"]["message"] == (
        "The selected model runtime is unavailable."
    )
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert "Internal runtime configuration details." not in str(data)


@pytest.mark.asyncio
async def test_infer_api_execution_failure(monkeypatch):
    async def fake_execute(**kwargs):
        raise InferenceExecutionError(
            "Internal provider connection details."
        )

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 502

    data = response.json()["detail"]

    assert data["status"] == "error"
    assert data["error"]["code"] == "INFERENCE_EXECUTION_FAILED"
    assert data["error"]["message"] == (
        "Inference could not be completed."
    )
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert "Internal provider connection details." not in str(data)


@pytest.mark.asyncio
async def test_infer_api_unexpected_execution_failure(monkeypatch):
    async def fake_execute(**kwargs):
        raise RuntimeError(
            "Sensitive internal provider configuration."
        )

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 502

    data = response.json()["detail"]

    assert data["status"] == "error"
    assert data["error"]["code"] == "INFERENCE_EXECUTION_FAILED"
    assert data["error"]["message"] == (
        "Inference could not be completed."
    )
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert "Sensitive internal provider configuration." not in str(data)


def test_infer_api_no_eligible_model(monkeypatch):
    def fake_route(**kwargs):
        raise NoEligibleModelError(
            ["Internal model filtering details."]
        )

    monkeypatch.setattr(
        infer_route.adaptive_router,
        "route",
        fake_route,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 422

    data = response.json()["detail"]

    assert data["status"] == "error"
    assert data["error"]["code"] == "NO_ELIGIBLE_MODEL"
    assert data["error"]["message"] == (
        "No model satisfies the request constraints."
    )
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert "Internal model filtering details." not in str(data)


@pytest.mark.asyncio
async def test_infer_api_reports_successful_fallback(monkeypatch):
    async def fake_execute(**kwargs):
        return make_execution_result(
            fallback_used=True,
            fallback_model="fallback-model",
            runtime_model="fallback-model",
            attempts=2,
        )

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 200

    execution = response.json()["execution"]

    assert execution["fallback_used"] is True
    assert execution["fallback_model"] == "fallback-model"
    assert execution["runtime_model"] == "fallback-model"
    assert execution["attempts"] == 2


@pytest.mark.asyncio
async def test_infer_api_reports_no_fallback_when_primary_succeeds(
    monkeypatch,
):
    async def fake_execute(**kwargs):
        return make_execution_result(
            fallback_used=False,
            fallback_model=None,
            runtime_model="qwen2.5:1.5b",
            attempts=1,
        )

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 200

    execution = response.json()["execution"]

    assert execution["fallback_used"] is False
    assert execution["fallback_model"] is None
    assert execution["runtime_model"] == "qwen2.5:1.5b"
    assert execution["attempts"] == 1


# RAG integration tests


@pytest.mark.asyncio
async def test_infer_skips_retrieval_when_not_requested(monkeypatch):
    async def unexpected_retrieval(**kwargs):
        pytest.fail("Retrieval should not run when it is disabled.")

    async def fake_execute(**kwargs):
        return make_execution_result()

    monkeypatch.setattr(
        infer_route.retrieval_service,
        "retrieve",
        unexpected_retrieval,
    )
    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 200

    retrieval = response.json()["retrieval"]

    assert retrieval["requested"] is False
    assert retrieval["used"] is False
    assert retrieval["status"] == "skipped"


@pytest.mark.asyncio
async def test_infer_uses_relevant_retrieved_context(monkeypatch):
    async def fake_initialize():
        return None

    async def fake_retrieve(**kwargs):
        return make_retrieval_result(
            accepted=True,
            context="Neural networks learn patterns from training data.",
            score=0.86,
            documents=[
                SimpleNamespace(
                    content="Neural networks learn patterns."
                )
            ],
        )

    captured = {}

    async def fake_execute(**kwargs):
        captured.update(kwargs)
        return make_execution_result()

    monkeypatch.setattr(
        infer_route.qdrant_store,
        "initialize",
        fake_initialize,
    )
    monkeypatch.setattr(
        infer_route.retrieval_service,
        "retrieve",
        fake_retrieve,
    )
    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={
            "prompt": "Explain neural networks.",
            "use_retrieval": True,
        },
    )

    assert response.status_code == 200

    retrieval = response.json()["retrieval"]

    assert retrieval["requested"] is True
    assert retrieval["used"] is True
    assert retrieval["status"] == "used"
    assert retrieval["quality_score"] == 0.86

    assert "Neural networks learn patterns" in captured["prompt"]
    assert "Explain neural networks." in captured["prompt"]


@pytest.mark.asyncio
async def test_infer_continues_without_context_when_quality_is_poor(
    monkeypatch,
):
    async def fake_initialize():
        return None

    async def fake_retrieve(**kwargs):
        return make_retrieval_result(
            accepted=False,
            context="",
            score=0.0,
        )

    captured = {}

    async def fake_execute(**kwargs):
        captured.update(kwargs)
        return make_execution_result()

    monkeypatch.setattr(
        infer_route.qdrant_store,
        "initialize",
        fake_initialize,
    )
    monkeypatch.setattr(
        infer_route.retrieval_service,
        "retrieve",
        fake_retrieve,
    )
    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={
            "prompt": "Explain neural networks.",
            "use_retrieval": True,
        },
    )

    assert response.status_code == 200

    retrieval = response.json()["retrieval"]

    assert retrieval["requested"] is True
    assert retrieval["used"] is False
    assert retrieval["status"] == "no_relevant_context"
    assert captured["prompt"] == "Explain neural networks."


@pytest.mark.asyncio
async def test_infer_continues_when_retrieval_is_unavailable(monkeypatch):
    async def fake_initialize():
        return None

    async def fake_retrieve(**kwargs):
        raise RuntimeError("Internal Qdrant connection details.")

    captured = {}

    async def fake_execute(**kwargs):
        captured.update(kwargs)
        return make_execution_result()

    monkeypatch.setattr(
        infer_route.qdrant_store,
        "initialize",
        fake_initialize,
    )
    monkeypatch.setattr(
        infer_route.retrieval_service,
        "retrieve",
        fake_retrieve,
    )
    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={
            "prompt": "Explain neural networks.",
            "use_retrieval": True,
        },
    )

    assert response.status_code == 200

    retrieval = response.json()["retrieval"]

    assert retrieval["requested"] is True
    assert retrieval["used"] is False
    assert retrieval["status"] == "unavailable"
    assert captured["prompt"] == "Explain neural networks."


# Database persistence tests


def test_successful_inference_is_persisted(
    monkeypatch,
    isolated_database,
):
    async def fake_execute(**kwargs):
        return make_execution_result()

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 200

    records = get_saved_records(isolated_database)

    assert len(records) == 1

    record = records[0]

    assert record.prompt == "Explain artificial intelligence."
    assert record.answer == response.json()["answer"]
    assert record.selected_model == response.json()["routing"]["selected_model"]
    assert record.provider == response.json()["routing"]["provider"]
    assert record.success is True
    assert record.input_tokens == 10
    assert record.output_tokens == 20
    assert record.execution_duration_ms == 1500.0
    assert record.fallback_used is False
    assert record.error is None


@pytest.mark.parametrize(
    ("exception", "expected_status", "expected_error"),
    [
        (
            UnsupportedRuntimeModelError("Internal runtime error."),
            503,
            "UnsupportedRuntimeModelError",
        ),
        (
            InferenceExecutionError("Internal execution error."),
            502,
            "InferenceExecutionError",
        ),
    ],
)
def test_failed_inference_is_persisted(
    monkeypatch,
    isolated_database,
    exception,
    expected_status,
    expected_error,
):
    async def fake_execute(**kwargs):
        raise exception

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == expected_status

    records = get_saved_records(isolated_database)

    assert len(records) == 1

    record = records[0]

    assert record.success is False
    assert record.selected_model
    assert record.provider
    assert record.error == expected_error
    assert record.prompt == "Explain artificial intelligence."
    assert record.execution_duration_ms >= 0
    assert record.input_tokens == 0
    assert record.output_tokens == 0


def test_unexpected_inference_failure_is_persisted(
    monkeypatch,
    isolated_database,
):
    async def fake_execute(**kwargs):
        raise RuntimeError("Sensitive internal execution details.")

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 502

    records = get_saved_records(isolated_database)

    assert len(records) == 1

    record = records[0]

    assert record.success is False
    assert record.error == "RuntimeError"
    assert record.prompt == "Explain artificial intelligence."


def test_fallback_status_is_persisted(
    monkeypatch,
    isolated_database,
):
    async def fake_execute(**kwargs):
        return make_execution_result(
            fallback_used=True,
            fallback_model="fallback-model",
            runtime_model="fallback-model",
            attempts=2,
        )

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 200

    records = get_saved_records(isolated_database)

    assert len(records) == 1
    assert records[0].fallback_used is True
    assert records[0].success is True


def test_database_failure_does_not_break_successful_inference(
    monkeypatch,
):
    async def fake_execute(**kwargs):
        return make_execution_result()

    def fail_persistence(*args, **kwargs):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )
    monkeypatch.setattr(
        DatabaseRepository,
        "create_inference_record",
        fail_persistence,
    )

    response = client.post(
        "/api/v1/infer",
        json={"prompt": "Explain artificial intelligence."},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_database_failure_does_not_expose_exception_in_logs(
    monkeypatch,
    caplog,
):
    async def fake_execute(**kwargs):
        return make_execution_result()

    def fail_persistence(*args, **kwargs):
        raise RuntimeError("Sensitive database connection details.")

    monkeypatch.setattr(
        infer_route.execution_service,
        "execute",
        fake_execute,
    )
    monkeypatch.setattr(
        DatabaseRepository,
        "create_inference_record",
        fail_persistence,
    )

    with caplog.at_level("ERROR", logger="neuroroute.api.infer"):
        response = client.post(
            "/api/v1/infer",
            json={"prompt": "Explain artificial intelligence."},
        )

    assert response.status_code == 200

    failure_records = [
        record
        for record in caplog.records
        if record.name == "neuroroute.api.infer"
        and record.msg == "inference_history_persistence_failed"
    ]

    assert len(failure_records) == 1
    assert failure_records[0].error_type == "RuntimeError"
    assert "Sensitive database connection details." not in caplog.text
