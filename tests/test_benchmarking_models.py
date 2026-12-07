
import math

import pytest

from backend.benchmarking.models import (
    BenchmarkCase,
    BenchmarkResult,
    BenchmarkSummary,
)


def make_result(**overrides):
    values = {
        "case_id": "case-1",
        "model_id": "balanced-local",
        "provider": "ollama",
        "success": True,
        "execution_duration_ms": 500.0,
        "input_tokens": 100,
        "output_tokens": 200,
        "tokens_per_second": 400.0,
        "estimated_cost_usd": 0.001,
        "quality_score": 0.9,
    }
    values.update(overrides)
    return BenchmarkResult(**values)


def make_summary(**overrides):
    result = make_result()
    values = {
        "total_cases": 1,
        "successful_cases": 1,
        "failed_cases": 0,
        "average_latency_ms": 500.0,
        "total_tokens_per_second": 400.0,
        "total_estimated_cost_usd": 0.001,
        "average_quality_score": 0.9,
        "results": (result,),
    }
    values.update(overrides)
    return BenchmarkSummary(**values)


def test_benchmark_case_defaults():
    case = BenchmarkCase(case_id="case-1", prompt="Hello")

    assert case.category == "general"
    assert case.expected_answer is None
    assert case.metadata == {}


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", ""),
        ("case_id", " "),
        ("prompt", ""),
        ("prompt", " "),
        ("category", ""),
        ("category", " "),
    ],
)
def test_benchmark_case_rejects_empty_required_strings(field, value):
    values = {
        "case_id": "case-1",
        "prompt": "Hello",
        "category": "general",
    }
    values[field] = value

    with pytest.raises(ValueError):
        BenchmarkCase(**values)


def test_benchmark_case_rejects_invalid_expected_answer():
    with pytest.raises(ValueError):
        BenchmarkCase(
            case_id="case-1",
            prompt="Hello",
            expected_answer=123,
        )


def test_benchmark_case_rejects_invalid_metadata():
    with pytest.raises(ValueError):
        BenchmarkCase(
            case_id="case-1",
            prompt="Hello",
            metadata=[],
        )


def test_benchmark_result_accepts_valid_values():
    result = make_result()

    assert result.success is True
    assert result.quality_score == 0.9
    assert result.provider == "ollama"


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", ""),
        ("model_id", ""),
        ("provider", ""),
        ("provider", " "),
    ],
)
def test_benchmark_result_rejects_empty_identifiers(field, value):
    with pytest.raises(ValueError):
        make_result(**{field: value})


@pytest.mark.parametrize("value", [1, "true", None])
def test_benchmark_result_rejects_invalid_success(value):
    with pytest.raises(ValueError):
        make_result(success=value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("execution_duration_ms", -1),
        ("execution_duration_ms", math.nan),
        ("execution_duration_ms", math.inf),
        ("execution_duration_ms", True),
        ("tokens_per_second", -1),
        ("tokens_per_second", math.nan),
        ("estimated_cost_usd", -1),
        ("estimated_cost_usd", math.inf),
    ],
)
def test_benchmark_result_rejects_invalid_measurements(field, value):
    with pytest.raises(ValueError):
        make_result(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_tokens", -1),
        ("input_tokens", 1.5),
        ("input_tokens", True),
        ("output_tokens", -1),
        ("output_tokens", "200"),
        ("output_tokens", False),
    ],
)
def test_benchmark_result_rejects_invalid_token_counts(field, value):
    with pytest.raises(ValueError):
        make_result(**{field: value})


@pytest.mark.parametrize("value", [-0.1, 1.1, math.nan, math.inf, True])
def test_benchmark_result_rejects_invalid_quality_score(value):
    with pytest.raises(ValueError):
        make_result(quality_score=value)


def test_benchmark_result_accepts_missing_optional_values():
    result = make_result(
        provider=None,
        quality_score=None,
        error=None,
    )

    assert result.provider is None
    assert result.quality_score is None


def test_benchmark_result_rejects_non_string_error():
    with pytest.raises(ValueError):
        make_result(error=123)


def test_benchmark_result_accepts_false_success():
    result = make_result(success=False)

    assert result.success is False


def test_benchmark_summary_accepts_valid_values():
    summary = make_summary()

    assert summary.total_cases == 1
    assert summary.successful_cases == 1
    assert summary.failed_cases == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_cases", -1),
        ("total_cases", True),
        ("successful_cases", -1),
        ("failed_cases", 1.5),
    ],
)
def test_benchmark_summary_rejects_invalid_counts(field, value):
    with pytest.raises(ValueError):
        make_summary(**{field: value})


def test_benchmark_summary_rejects_inconsistent_counts():
    with pytest.raises(ValueError):
        make_summary(successful_cases=0, failed_cases=0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("average_latency_ms", -1),
        ("average_latency_ms", math.nan),
        ("total_tokens_per_second", math.inf),
        ("total_estimated_cost_usd", -0.1),
    ],
)
def test_benchmark_summary_rejects_invalid_measurements(field, value):
    with pytest.raises(ValueError):
        make_summary(**{field: value})


@pytest.mark.parametrize("value", [-0.1, 1.1, math.nan, math.inf, True])
def test_benchmark_summary_rejects_invalid_quality(value):
    with pytest.raises(ValueError):
        make_summary(average_quality_score=value)


def test_benchmark_summary_rejects_non_tuple_results():
    with pytest.raises(ValueError):
        make_summary(results=[])


def test_benchmark_summary_rejects_wrong_result_count():
    with pytest.raises(ValueError):
        make_summary(results=())


def test_benchmark_summary_rejects_invalid_result_objects():
    with pytest.raises(ValueError):
        make_summary(results=("not-a-result",))


def test_benchmark_summary_accepts_empty_dataset():
    summary = BenchmarkSummary(
        total_cases=0,
        successful_cases=0,
        failed_cases=0,
        average_latency_ms=0.0,
        total_tokens_per_second=0.0,
        total_estimated_cost_usd=0.0,
        average_quality_score=None,
        results=(),
    )

    assert summary.total_cases == 0
    assert summary.average_quality_score is None
