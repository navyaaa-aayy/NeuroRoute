
from unittest.mock import AsyncMock

import pytest

from backend.benchmarking.models import (
    BenchmarkCase,
    BenchmarkResult,
    BenchmarkSummary,
)
from backend.benchmarking.service import BenchmarkService
from backend.inference.execution_service import (
    InferenceExecutionService,
)
from backend.inference.model_registry import (
    ModelCapability,
    ModelProfile,
    ModelRegistry,
)
from backend.inference.providers.base import (
    GenerationResult,
    ProviderError,
)
from backend.inference.runtime_config import RuntimeTarget
from backend.schemas.request import QualityLevel


@pytest.fixture
def benchmark_case():
    return BenchmarkCase(
        case_id="case-001",
        prompt="Explain what artificial intelligence is.",
        expected_answer=(
            "Artificial intelligence enables machines to perform tasks."
        ),
        category="general",
    )


@pytest.fixture
def model_profile():
    return ModelProfile(
        model_id="test-model",
        provider="ollama",
        display_name="Test Model",
        capabilities=frozenset({
            ModelCapability.GENERAL,
        }),
        input_cost_per_1k_tokens=0.001,
        output_cost_per_1k_tokens=0.002,
        estimated_latency_ms=1000,
        max_context_tokens=4096,
        quality_score=0.8,
        is_available=True,
    )


@pytest.fixture
def model_registry(model_profile):
    registry = ModelRegistry()
    registry.register(model_profile)
    return registry


@pytest.fixture
def generation_result():
    return GenerationResult(
        model="test-runtime-model",
        response=(
            "Artificial intelligence enables machines "
            "to perform tasks."
        ),
        input_tokens=12,
        output_tokens=20,
        total_duration_ms=1500.0,
    )


@pytest.fixture
def fake_provider(generation_result):
    provider = AsyncMock()
    provider.generate.return_value = generation_result
    return provider


@pytest.fixture
def execution_service(fake_provider):
    return InferenceExecutionService(
        provider=fake_provider,
        runtime_map={
            "test-model": RuntimeTarget(
                provider="ollama",
                model="test-runtime-model",
            ),
        },
        max_retries=0,
    )


@pytest.fixture
def benchmark_service(model_registry, execution_service):
    return BenchmarkService(
        model_registry=model_registry,
        execution_service=execution_service,
    )


def test_benchmark_service_requires_model_registry(execution_service):
    with pytest.raises(TypeError, match="model_registry"):
        BenchmarkService(
            model_registry="invalid",
            execution_service=execution_service,
        )


def test_benchmark_service_requires_execution_service(model_registry):
    with pytest.raises(TypeError, match="execution_service"):
        BenchmarkService(
            model_registry=model_registry,
            execution_service="invalid",
        )


def test_benchmark_service_rejects_invalid_cost_estimator(
    model_registry,
    execution_service,
):
    with pytest.raises(TypeError, match="cost_estimator"):
        BenchmarkService(
            model_registry=model_registry,
            execution_service=execution_service,
            cost_estimator="invalid",
        )


@pytest.mark.asyncio
async def test_benchmark_model_success(
    benchmark_service,
    benchmark_case,
    fake_provider,
):
    result = await benchmark_service.benchmark_model(
        case=benchmark_case,
        model_id="test-model",
    )

    assert isinstance(result, BenchmarkResult)
    assert result.case_id == "case-001"
    assert result.model_id == "test-model"
    assert result.provider == "ollama"
    assert result.success is True
    assert result.input_tokens == 12
    assert result.output_tokens == 20
    assert result.execution_duration_ms >= 0
    assert result.tokens_per_second >= 0
    assert result.estimated_cost_usd > 0
    assert result.quality_score is not None
    assert result.error is None

    fake_provider.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_benchmark_model_without_expected_answer(
    benchmark_service,
    fake_provider,
):
    case = BenchmarkCase(
        case_id="case-002",
        prompt="Explain machine learning.",
    )

    result = await benchmark_service.benchmark_model(
        case=case,
        model_id="test-model",
    )

    assert result.success is True
    assert result.quality_score is None


@pytest.mark.asyncio
async def test_benchmark_model_rejects_invalid_case(benchmark_service):
    with pytest.raises(TypeError, match="BenchmarkCase"):
        await benchmark_service.benchmark_model(
            case="invalid",
            model_id="test-model",
        )


@pytest.mark.asyncio
async def test_benchmark_model_rejects_empty_model_id(
    benchmark_service,
    benchmark_case,
):
    with pytest.raises(ValueError, match="model_id"):
        await benchmark_service.benchmark_model(
            case=benchmark_case,
            model_id=" ",
        )


@pytest.mark.asyncio
async def test_benchmark_model_rejects_unknown_model(
    benchmark_service,
    benchmark_case,
):
    with pytest.raises(ValueError, match="Unknown benchmark model"):
        await benchmark_service.benchmark_model(
            case=benchmark_case,
            model_id="unknown-model",
        )


@pytest.mark.asyncio
async def test_benchmark_model_rejects_invalid_quality_level(
    benchmark_service,
    benchmark_case,
):
    with pytest.raises(ValueError, match="QualityLevel"):
        await benchmark_service.benchmark_model(
            case=benchmark_case,
            model_id="test-model",
            quality_level="invalid",
        )


@pytest.mark.asyncio
async def test_benchmark_model_unavailable_model(
    execution_service,
    benchmark_case,
):
    registry = ModelRegistry()
    registry.register(
        ModelProfile(
            model_id="unavailable-model",
            provider="ollama",
            display_name="Unavailable Model",
            capabilities=frozenset({
                ModelCapability.GENERAL,
            }),
            input_cost_per_1k_tokens=0.0,
            output_cost_per_1k_tokens=0.0,
            estimated_latency_ms=1000,
            max_context_tokens=4096,
            quality_score=0.5,
            is_available=False,
        )
    )

    service = BenchmarkService(
        model_registry=registry,
        execution_service=execution_service,
    )

    result = await service.benchmark_model(
        case=benchmark_case,
        model_id="unavailable-model",
    )

    assert result.success is False
    assert result.error == "Model is not available."
    assert result.input_tokens == 0
    assert result.output_tokens == 0


@pytest.mark.asyncio
async def test_benchmark_model_execution_failure(
    benchmark_service,
    benchmark_case,
    fake_provider,
):
    fake_provider.generate.side_effect = ProviderError(
        "Sensitive provider detail",
        retryable=False,
    )

    result = await benchmark_service.benchmark_model(
        case=benchmark_case,
        model_id="test-model",
    )

    assert result.success is False
    assert result.error == "Benchmark execution failed."
    assert "Sensitive provider detail" not in result.error
    assert "InferenceExecutionError" not in result.error
    assert result.estimated_cost_usd == 0.0
    assert result.quality_score is None


@pytest.mark.asyncio
async def test_benchmark_model_unexpected_failure_is_sanitized(
    benchmark_service,
    benchmark_case,
    fake_provider,
):
    fake_provider.generate.side_effect = RuntimeError(
        "Sensitive internal configuration detail"
    )

    result = await benchmark_service.benchmark_model(
        case=benchmark_case,
        model_id="test-model",
    )

    assert result.success is False
    assert result.error == "Unexpected benchmark execution failure."
    assert "Sensitive internal configuration detail" not in result.error


@pytest.mark.asyncio
async def test_benchmark_model_uses_requested_quality_level(
    benchmark_service,
    benchmark_case,
    fake_provider,
):
    await benchmark_service.benchmark_model(
        case=benchmark_case,
        model_id="test-model",
        quality_level=QualityLevel.PREMIUM,
    )

    call_kwargs = fake_provider.generate.await_args.kwargs

    assert call_kwargs["max_tokens"] == (
        InferenceExecutionService.OUTPUT_TOKEN_LIMITS[
            QualityLevel.PREMIUM
        ]
    )


@pytest.mark.asyncio
async def test_benchmark_cases_runs_all_cases(
    benchmark_service,
    benchmark_case,
):
    second_case = BenchmarkCase(
        case_id="case-002",
        prompt="What is deep learning?",
    )

    summary = await benchmark_service.benchmark_cases(
        cases=[benchmark_case, second_case],
        model_ids=["test-model"],
    )

    assert isinstance(summary, BenchmarkSummary)
    assert summary.total_cases == 2
    assert summary.successful_cases == 2
    assert summary.failed_cases == 0
    assert len(summary.results) == 2


@pytest.mark.asyncio
async def test_benchmark_cases_runs_multiple_models(
    execution_service,
    benchmark_case,
):
    registry = ModelRegistry()

    for model_id in ("model-one", "model-two"):
        registry.register(
            ModelProfile(
                model_id=model_id,
                provider="ollama",
                display_name=model_id,
                capabilities=frozenset({
                    ModelCapability.GENERAL,
                }),
                input_cost_per_1k_tokens=0.001,
                output_cost_per_1k_tokens=0.002,
                estimated_latency_ms=1000,
                max_context_tokens=4096,
                quality_score=0.8,
                is_available=True,
            )
        )

    execution_service.runtime_map = {
        "model-one": RuntimeTarget(
            provider="ollama",
            model="test-runtime-model",
        ),
        "model-two": RuntimeTarget(
            provider="ollama",
            model="test-runtime-model",
        ),
    }

    service = BenchmarkService(
        model_registry=registry,
        execution_service=execution_service,
    )

    summary = await service.benchmark_cases(
        cases=[benchmark_case],
        model_ids=["model-one", "model-two"],
    )

    assert summary.total_cases == 2
    assert summary.successful_cases == 2
    assert {
        result.model_id for result in summary.results
    } == {"model-one", "model-two"}


@pytest.mark.asyncio
async def test_benchmark_cases_defaults_to_available_models(
    benchmark_service,
    benchmark_case,
):
    summary = await benchmark_service.benchmark_cases(
        cases=[benchmark_case],
    )

    assert summary.total_cases == 1
    assert summary.results[0].model_id == "test-model"


@pytest.mark.asyncio
async def test_benchmark_cases_rejects_empty_model_list(
    benchmark_service,
    benchmark_case,
):
    with pytest.raises(ValueError, match="At least one"):
        await benchmark_service.benchmark_cases(
            cases=[benchmark_case],
            model_ids=[],
        )


@pytest.mark.asyncio
async def test_benchmark_cases_rejects_unknown_model(
    benchmark_service,
    benchmark_case,
):
    with pytest.raises(ValueError, match="Unknown benchmark model"):
        await benchmark_service.benchmark_cases(
            cases=[benchmark_case],
            model_ids=["unknown-model"],
        )


@pytest.mark.asyncio
async def test_benchmark_cases_rejects_duplicate_models(
    benchmark_service,
    benchmark_case,
):
    with pytest.raises(ValueError, match="Duplicate"):
        await benchmark_service.benchmark_cases(
            cases=[benchmark_case],
            model_ids=["test-model", "test-model"],
        )


@pytest.mark.asyncio
async def test_benchmark_cases_rejects_invalid_cases(benchmark_service):
    with pytest.raises(TypeError, match="BenchmarkCase"):
        await benchmark_service.benchmark_cases(
            cases=["invalid"],
            model_ids=["test-model"],
        )


@pytest.mark.asyncio
async def test_benchmark_cases_rejects_string_cases(benchmark_service):
    with pytest.raises(TypeError, match="sequence"):
        await benchmark_service.benchmark_cases(
            cases="invalid",
            model_ids=["test-model"],
        )


@pytest.mark.asyncio
async def test_benchmark_cases_rejects_string_model_ids(
    benchmark_service,
    benchmark_case,
):
    with pytest.raises(TypeError, match="sequence"):
        await benchmark_service.benchmark_cases(
            cases=[benchmark_case],
            model_ids="test-model",
        )


def test_summarize_results_with_successful_results():
    results = [
        BenchmarkResult(
            case_id="case-001",
            model_id="model-one",
            provider="ollama",
            success=True,
            execution_duration_ms=1000.0,
            input_tokens=10,
            output_tokens=20,
            tokens_per_second=20.0,
            estimated_cost_usd=0.01,
            quality_score=0.8,
        ),
        BenchmarkResult(
            case_id="case-002",
            model_id="model-one",
            provider="ollama",
            success=True,
            execution_duration_ms=2000.0,
            input_tokens=15,
            output_tokens=30,
            tokens_per_second=15.0,
            estimated_cost_usd=0.02,
            quality_score=1.0,
        ),
    ]

    summary = BenchmarkService.summarize_results(results)

    assert summary.total_cases == 2
    assert summary.successful_cases == 2
    assert summary.failed_cases == 0
    assert summary.average_latency_ms == 1500.0
    assert summary.total_tokens_per_second == pytest.approx(50 / 3)
    assert summary.total_estimated_cost_usd == pytest.approx(0.03)
    assert summary.average_quality_score == pytest.approx(0.9)


def test_summarize_results_with_failures():
    results = [
        BenchmarkResult(
            case_id="case-001",
            model_id="model-one",
            provider="ollama",
            success=True,
            execution_duration_ms=1000.0,
            input_tokens=10,
            output_tokens=20,
            tokens_per_second=20.0,
            estimated_cost_usd=0.01,
            quality_score=0.8,
        ),
        BenchmarkResult(
            case_id="case-002",
            model_id="model-one",
            provider="ollama",
            success=False,
            execution_duration_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            tokens_per_second=0.0,
            estimated_cost_usd=0.0,
            quality_score=None,
            error="Inference failed",
        ),
    ]

    summary = BenchmarkService.summarize_results(results)

    assert summary.total_cases == 2
    assert summary.successful_cases == 1
    assert summary.failed_cases == 1
    assert summary.average_quality_score == 0.8


def test_summarize_results_without_quality_scores():
    result = BenchmarkResult(
        case_id="case-001",
        model_id="model-one",
        provider="ollama",
        success=True,
        execution_duration_ms=1000.0,
        input_tokens=10,
        output_tokens=20,
        tokens_per_second=20.0,
        estimated_cost_usd=0.01,
        quality_score=None,
    )

    summary = BenchmarkService.summarize_results([result])

    assert summary.average_quality_score is None


def test_summarize_results_empty():
    summary = BenchmarkService.summarize_results([])

    assert summary.total_cases == 0
    assert summary.successful_cases == 0
    assert summary.failed_cases == 0
    assert summary.average_latency_ms == 0.0
    assert summary.total_tokens_per_second == 0.0
    assert summary.total_estimated_cost_usd == 0.0
    assert summary.average_quality_score is None


def test_summarize_results_rejects_invalid_items():
    with pytest.raises(TypeError, match="BenchmarkResult"):
        BenchmarkService.summarize_results(["invalid"])


def test_summarize_results_rejects_string_input():
    with pytest.raises(TypeError, match="sequence"):
        BenchmarkService.summarize_results("invalid")
