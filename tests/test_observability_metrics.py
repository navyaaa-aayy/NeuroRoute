
import threading

import pytest

from backend.observability.metrics import InferenceMetrics


@pytest.fixture
def metrics():
    return InferenceMetrics()


def test_initial_metrics_are_zero(metrics):
    result = metrics.get_metrics()

    assert result["total_requests"] == 0
    assert result["successful_requests"] == 0
    assert result["failed_requests"] == 0
    assert result["fallback_requests"] == 0
    assert result["total_input_tokens"] == 0
    assert result["total_output_tokens"] == 0
    assert result["average_execution_duration_ms"] == 0.0
    assert result["success_rate"] == 0.0


def test_record_success(metrics):
    metrics.record_success(
        input_tokens=100,
        output_tokens=50,
        execution_duration_ms=250.0,
    )

    result = metrics.get_metrics()

    assert result["total_requests"] == 1
    assert result["successful_requests"] == 1
    assert result["failed_requests"] == 0
    assert result["total_input_tokens"] == 100
    assert result["total_output_tokens"] == 50
    assert result["average_execution_duration_ms"] == 250.0
    assert result["success_rate"] == 1.0


def test_record_failure(metrics):
    metrics.record_failure()

    result = metrics.get_metrics()

    assert result["total_requests"] == 1
    assert result["failed_requests"] == 1
    assert result["successful_requests"] == 0
    assert result["success_rate"] == 0.0


def test_record_fallback_success(metrics):
    metrics.record_success(
        input_tokens=100,
        output_tokens=50,
        execution_duration_ms=300.0,
        fallback_used=True,
    )

    result = metrics.get_metrics()

    assert result["fallback_requests"] == 1
    assert result["successful_requests"] == 1


def test_average_execution_duration(metrics):
    metrics.record_success(10, 20, 100.0)
    metrics.record_success(10, 20, 300.0)

    result = metrics.get_metrics()

    assert result["average_execution_duration_ms"] == 200.0


def test_success_rate(metrics):
    metrics.record_success(10, 20, 100.0)
    metrics.record_success(10, 20, 100.0)
    metrics.record_failure()

    result = metrics.get_metrics()

    assert result["success_rate"] == pytest.approx(0.6667)
    assert result["total_requests"] == 3


def test_reset_metrics(metrics):
    metrics.record_success(100, 50, 250.0, fallback_used=True)
    metrics.record_failure()

    metrics.reset()

    result = metrics.get_metrics()

    assert result["total_requests"] == 0
    assert result["successful_requests"] == 0
    assert result["failed_requests"] == 0
    assert result["fallback_requests"] == 0
    assert result["total_input_tokens"] == 0
    assert result["total_output_tokens"] == 0
    assert result["average_execution_duration_ms"] == 0.0
    assert result["success_rate"] == 0.0


def test_metrics_are_thread_safe(metrics):
    thread_count = 10
    records_per_thread = 100

    def record_metrics():
        for _ in range(records_per_thread):
            metrics.record_success(
                input_tokens=10,
                output_tokens=5,
                execution_duration_ms=20.0,
            )

    threads = [
        threading.Thread(target=record_metrics)
        for _ in range(thread_count)
    ]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    result = metrics.get_metrics()

    assert result["total_requests"] == 1000
    assert result["successful_requests"] == 1000
    assert result["total_input_tokens"] == 10000
    assert result["total_output_tokens"] == 5000
    assert result["average_execution_duration_ms"] == 20.0
