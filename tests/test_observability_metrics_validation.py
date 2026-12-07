
import math

import pytest

from backend.observability.metrics import InferenceMetrics


@pytest.fixture
def metrics():
    return InferenceMetrics()


@pytest.mark.parametrize(
    "input_tokens",
    [-1, 1.5, "10", True, None],
)
def test_record_success_rejects_invalid_input_tokens(
    metrics,
    input_tokens,
):
    with pytest.raises((TypeError, ValueError)):
        metrics.record_success(
            input_tokens=input_tokens,
            output_tokens=10,
            execution_duration_ms=10.0,
        )

    assert metrics.get_metrics()["total_requests"] == 0


@pytest.mark.parametrize(
    "output_tokens",
    [-1, 1.5, "10", True, None],
)
def test_record_success_rejects_invalid_output_tokens(
    metrics,
    output_tokens,
):
    with pytest.raises((TypeError, ValueError)):
        metrics.record_success(
            input_tokens=10,
            output_tokens=output_tokens,
            execution_duration_ms=10.0,
        )

    assert metrics.get_metrics()["total_requests"] == 0


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf"), float("-inf"), "10", True, None],
)
def test_record_success_rejects_invalid_duration(
    metrics,
    duration,
):
    with pytest.raises((TypeError, ValueError)):
        metrics.record_success(
            input_tokens=10,
            output_tokens=10,
            execution_duration_ms=duration,
        )

    assert metrics.get_metrics()["total_requests"] == 0


@pytest.mark.parametrize(
    "fallback_used",
    [1, 0, "true", None],
)
def test_record_success_rejects_invalid_fallback_flag(
    metrics,
    fallback_used,
):
    with pytest.raises(TypeError):
        metrics.record_success(
            input_tokens=10,
            output_tokens=10,
            execution_duration_ms=10.0,
            fallback_used=fallback_used,
        )

    assert metrics.get_metrics()["total_requests"] == 0


def test_record_success_accepts_zero_values(metrics):
    metrics.record_success(
        input_tokens=0,
        output_tokens=0,
        execution_duration_ms=0.0,
    )

    data = metrics.get_metrics()

    assert data["total_requests"] == 1
    assert data["successful_requests"] == 1
    assert data["total_input_tokens"] == 0
    assert data["total_output_tokens"] == 0
    assert data["average_execution_duration_ms"] == 0.0


def test_record_success_accepts_integer_duration(metrics):
    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=25,
    )

    assert (
        metrics.get_metrics()["average_execution_duration_ms"]
        == 25.0
    )


def test_invalid_record_does_not_corrupt_existing_metrics(metrics):
    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=25.0,
    )

    with pytest.raises(ValueError):
        metrics.record_success(
            input_tokens=10,
            output_tokens=20,
            execution_duration_ms=math.nan,
        )

    data = metrics.get_metrics()

    assert data["total_requests"] == 1
    assert data["successful_requests"] == 1
    assert data["total_input_tokens"] == 10
    assert data["total_output_tokens"] == 20
    assert data["average_execution_duration_ms"] == 25.0
