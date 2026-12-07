
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.core.complexity import ComplexityEstimator
from backend.evaluation.models import EvaluationCase, EvaluationResult
from backend.evaluation.service import EvaluationService
from backend.inference.execution_service import (
    InferenceExecutionError,
    InferenceExecutionService,
)
from backend.inference.providers.base import (
    GenerationResult,
    ProviderError,
)
from backend.inference.runtime_config import RuntimeTarget
from backend.orchestration.router import AdaptiveRouter
from backend.orchestration.routing_exceptions import NoEligibleModelError
from backend.schemas.request import QualityLevel


class FakeProvider:
    def __init__(self, response="AI helps people.", error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def generate(
        self,
        prompt,
        model,
        temperature,
        max_tokens,
    ):
        self.calls.append({
            "prompt": prompt,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        })

        if self.error is not None:
            raise self.error

        return GenerationResult(
            model=model,
            response=self.response,
            input_tokens=10,
            output_tokens=5,
            total_duration_ms=20.0,
            load_duration_ms=2.0,
        )


@pytest.fixture
def evaluation_dependencies(monkeypatch):
    complexity_estimator = ComplexityEstimator()
    adaptive_router = AdaptiveRouter(
        __import__(
            "backend.inference.default_models",
            fromlist=["create_default_registry"],
        ).create_default_registry()
    )

    provider = FakeProvider()

    execution_service = InferenceExecutionService(
        providers={"ollama": provider},
        runtime_map={
            "test-model": RuntimeTarget(
                provider="ollama",
                model="test-runtime",
            )
        },
        max_retries=0,
    )

    decision = SimpleNamespace(
        selected_model="test-model",
        provider="ollama",
        strategy="balanced",
    )

    monkeypatch.setattr(
        adaptive_router,
        "route",
        lambda request, complexity: decision,
    )

    service = EvaluationService(
        complexity_estimator=complexity_estimator,
        adaptive_router=adaptive_router,
        execution_service=execution_service,
    )

    return service, provider, adaptive_router, decision


@pytest.mark.asyncio
async def test_evaluate_case_returns_successful_result(
    evaluation_dependencies,
):
    service, provider, _, _ = evaluation_dependencies

    case = EvaluationCase(
        case_id="case-1",
        prompt="Explain AI.",
        expected_answer="AI helps people.",
    )

    result = await service.evaluate_case(case)

    assert isinstance(result, EvaluationResult)
    assert result.case_id == "case-1"
    assert result.actual_answer == "AI helps people."
    assert result.exact_match is True
    assert result.passed is True
    assert result.relevance_score == 1.0
    assert result.provider == "ollama"
    assert result.error is None
    assert result.execution_duration_ms >= 0
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_evaluate_case_uses_requested_quality_level(
    evaluation_dependencies,
):
    service, provider, _, _ = evaluation_dependencies

    case = EvaluationCase(
        case_id="case-quality",
        prompt="Explain AI.",
        expected_answer="AI helps people.",
    )

    await service.evaluate_case(
        case,
        quality_level=QualityLevel.ECONOMY,
    )

    assert provider.calls[0]["max_tokens"] == 256


@pytest.mark.asyncio
async def test_evaluate_case_marks_incorrect_answer_as_failed(
    evaluation_dependencies,
):
    service, provider, _, _ = evaluation_dependencies

    provider.response = "Completely unrelated response."

    case = EvaluationCase(
        case_id="case-incorrect",
        prompt="Explain AI.",
        expected_answer="AI helps people.",
    )

    result = await service.evaluate_case(case)

    assert result.passed is False
    assert result.exact_match is False
    assert result.relevance_score < 0.5


@pytest.mark.asyncio
async def test_evaluate_case_respects_relevance_threshold(
    evaluation_dependencies,
):
    service, provider, _, _ = evaluation_dependencies

    provider.response = "AI helps."

    case = EvaluationCase(
        case_id="case-threshold",
        prompt="Explain AI.",
        expected_answer="AI helps people.",
    )

    result = await service.evaluate_case(
        case,
        relevance_threshold=0.5,
    )

    assert result.relevance_score > 0
    assert result.passed is True


@pytest.mark.asyncio
async def test_evaluate_case_returns_failure_when_routing_fails(
    evaluation_dependencies,
    monkeypatch,
):
    service, _, adaptive_router, _ = evaluation_dependencies

    def fail_routing(request, complexity):
        raise NoEligibleModelError("No eligible model.")

    monkeypatch.setattr(adaptive_router, "route", fail_routing)

    case = EvaluationCase(
        case_id="case-routing-failure",
        prompt="Explain AI.",
        expected_answer="AI helps people.",
    )

    result = await service.evaluate_case(case)

    assert result.passed is False
    assert result.actual_answer == ""
    assert result.relevance_score == 0.0
    assert result.provider is None
    assert "NoEligibleModelError" in result.error


@pytest.mark.asyncio
async def test_evaluate_case_returns_failure_when_execution_fails(
    evaluation_dependencies,
    monkeypatch,
):
    service, _, _, _ = evaluation_dependencies

    async def fail_execution(**kwargs):
        raise InferenceExecutionError("Execution failed.")

    monkeypatch.setattr(
        service.execution_service,
        "execute",
        fail_execution,
    )

    case = EvaluationCase(
        case_id="case-execution-failure",
        prompt="Explain AI.",
        expected_answer="AI helps people.",
    )

    result = await service.evaluate_case(case)

    assert result.passed is False
    assert result.actual_answer == ""
    assert result.provider == "ollama"
    assert "InferenceExecutionError" in result.error


@pytest.mark.asyncio
async def test_evaluate_case_disables_retrieval(
    evaluation_dependencies,
    monkeypatch,
):
    service, _, adaptive_router, _ = evaluation_dependencies

    captured = {}

    def capture_request(request, complexity):
        captured["request"] = request

        return SimpleNamespace(
            selected_model="test-model",
            provider="ollama",
        )

    monkeypatch.setattr(
        adaptive_router,
        "route",
        capture_request,
    )

    case = EvaluationCase(
        case_id="case-no-retrieval",
        prompt="Explain AI.",
        expected_answer="AI helps people.",
    )

    await service.evaluate_case(case)

    assert captured["request"].use_retrieval is False


def test_summarize_results_calculates_aggregate_metrics():
    results = [
        EvaluationResult(
            case_id="one",
            actual_answer="Correct answer",
            relevance_score=1.0,
            exact_match=True,
            passed=True,
            execution_duration_ms=100.0,
        ),
        EvaluationResult(
            case_id="two",
            actual_answer="Partial answer",
            relevance_score=0.5,
            exact_match=False,
            passed=True,
            execution_duration_ms=200.0,
        ),
        EvaluationResult(
            case_id="three",
            actual_answer="Wrong answer",
            relevance_score=0.0,
            exact_match=False,
            passed=False,
            execution_duration_ms=300.0,
        ),
    ]

    summary = EvaluationService.summarize_results(results)

    assert summary.total_cases == 3
    assert summary.passed_cases == 2
    assert summary.failed_cases == 1
    assert summary.average_relevance_score == 0.5
    assert summary.exact_match_rate == pytest.approx(1 / 3)
    assert summary.average_execution_duration_ms == 200.0
    assert len(summary.results) == 3


def test_summarize_results_handles_empty_collection():
    summary = EvaluationService.summarize_results([])

    assert summary.total_cases == 0
    assert summary.passed_cases == 0
    assert summary.failed_cases == 0
    assert summary.average_relevance_score == 0.0
    assert summary.exact_match_rate == 0.0
    assert summary.average_execution_duration_ms == 0.0
    assert summary.results == ()


def test_summarize_results_rejects_invalid_items():
    with pytest.raises(TypeError):
        EvaluationService.summarize_results(["invalid"])


@pytest.mark.asyncio
async def test_evaluate_cases_processes_multiple_cases(
    evaluation_dependencies,
):
    service, provider, _, _ = evaluation_dependencies

    cases = [
        EvaluationCase(
            case_id="batch-1",
            prompt="Explain AI.",
            expected_answer="AI helps people.",
        ),
        EvaluationCase(
            case_id="batch-2",
            prompt="Describe AI.",
            expected_answer="AI helps people.",
        ),
    ]

    summary = await service.evaluate_cases(cases)

    assert summary.total_cases == 2
    assert summary.passed_cases == 2
    assert summary.failed_cases == 0
    assert len(summary.results) == 2
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_evaluate_cases_continues_after_execution_failure(
    evaluation_dependencies,
    monkeypatch,
):
    service, _, _, _ = evaluation_dependencies

    original_execute = service.execution_service.execute
    call_count = 0

    async def fail_first_execution(**kwargs):
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            raise InferenceExecutionError("First execution failed.")

        return await original_execute(**kwargs)

    monkeypatch.setattr(
        service.execution_service,
        "execute",
        fail_first_execution,
    )

    cases = [
        EvaluationCase(
            case_id="failure",
            prompt="Explain AI.",
            expected_answer="AI helps people.",
        ),
        EvaluationCase(
            case_id="success",
            prompt="Describe AI.",
            expected_answer="AI helps people.",
        ),
    ]

    summary = await service.evaluate_cases(cases)

    assert summary.total_cases == 2
    assert summary.failed_cases == 1
    assert summary.passed_cases == 1
    assert summary.results[0].error is not None
    assert summary.results[1].passed is True


@pytest.mark.asyncio
async def test_evaluate_cases_rejects_invalid_items(
    evaluation_dependencies,
):
    service, _, _, _ = evaluation_dependencies

    with pytest.raises(TypeError):
        await service.evaluate_cases(["invalid"])
