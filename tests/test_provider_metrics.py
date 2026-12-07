
import pytest

from backend.observability.metrics import InferenceMetrics


@pytest.fixture
def metrics():
    return InferenceMetrics()


def test_success_is_recorded_for_correct_provider(metrics):
    metrics.record_success(
        input_tokens=100,
        output_tokens=200,
        execution_duration_ms=150.0,
        provider="openai",
    )

    data = metrics.get_metrics()

    assert data["providers"]["openai"]["total_requests"] == 1
    assert data["providers"]["openai"]["successful_requests"] == 1
    assert data["providers"]["openai"]["failed_requests"] == 0
    assert data["providers"]["openai"]["total_input_tokens"] == 100
    assert data["providers"]["openai"]["total_output_tokens"] == 200


def test_fallback_success_is_recorded_for_fallback_provider(metrics):
    metrics.record_success(
        input_tokens=50,
        output_tokens=100,
        execution_duration_ms=250.0,
        fallback_used=True,
        provider="ollama",
    )

    data = metrics.get_metrics()
    provider_data = data["providers"]["ollama"]

    assert provider_data["fallback_requests"] == 1
    assert provider_data["successful_requests"] == 1
    assert provider_data["total_requests"] == 1


def test_failure_is_recorded_for_correct_provider(metrics):
    metrics.record_failure(provider="anthropic")

    data = metrics.get_metrics()
    provider_data = data["providers"]["anthropic"]

    assert provider_data["total_requests"] == 1
    assert provider_data["failed_requests"] == 1
    assert provider_data["successful_requests"] == 0
    assert provider_data["success_rate"] == 0.0


def test_multiple_providers_have_independent_metrics(metrics):
    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=100.0,
        provider="ollama",
    )

    metrics.record_success(
        input_tokens=30,
        output_tokens=40,
        execution_duration_ms=200.0,
        provider="openai",
    )

    metrics.record_failure(provider="anthropic")

    data = metrics.get_metrics()

    assert data["providers"]["ollama"]["total_requests"] == 1
    assert data["providers"]["openai"]["total_requests"] == 1
    assert data["providers"]["anthropic"]["total_requests"] == 1

    assert data["providers"]["ollama"]["total_input_tokens"] == 10
    assert data["providers"]["openai"]["total_input_tokens"] == 30
    assert data["providers"]["anthropic"]["failed_requests"] == 1


def test_provider_latency_and_success_rate_are_calculated(metrics):
    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=100.0,
        provider="openai",
    )

    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=300.0,
        provider="openai",
    )

    metrics.record_failure(provider="openai")

    provider_data = metrics.get_metrics()["providers"]["openai"]

    assert provider_data["average_execution_duration_ms"] == 200.0
    assert provider_data["success_rate"] == 0.6667
    assert provider_data["total_requests"] == 3


def test_aggregate_metrics_include_all_providers(metrics):
    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=100.0,
        provider="ollama",
    )

    metrics.record_success(
        input_tokens=30,
        output_tokens=40,
        execution_duration_ms=200.0,
        provider="openai",
    )

    metrics.record_failure(provider="anthropic")

    data = metrics.get_metrics()

    assert data["total_requests"] == 3
    assert data["successful_requests"] == 2
    assert data["failed_requests"] == 1
    assert data["total_input_tokens"] == 40
    assert data["total_output_tokens"] == 60
    assert data["average_execution_duration_ms"] == 150.0


def test_calls_without_provider_preserve_aggregate_only_behavior(metrics):
    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=50.0,
    )

    metrics.record_failure()

    data = metrics.get_metrics()

    assert data["total_requests"] == 2
    assert data["successful_requests"] == 1
    assert data["failed_requests"] == 1
    assert data["providers"] == {}


def test_reset_clears_aggregate_and_provider_metrics(metrics):
    metrics.record_success(
        input_tokens=10,
        output_tokens=20,
        execution_duration_ms=50.0,
        provider="openai",
    )

    metrics.record_failure(provider="anthropic")

    metrics.reset()

    data = metrics.get_metrics()

    assert data["total_requests"] == 0
    assert data["successful_requests"] == 0
    assert data["failed_requests"] == 0
    assert data["providers"] == {}


@pytest.mark.parametrize("provider", ["", " ", 123, True])
def test_invalid_provider_names_are_rejected(metrics, provider):
    with pytest.raises(ValueError):
        metrics.record_success(
            input_tokens=10,
            output_tokens=20,
            execution_duration_ms=50.0,
            provider=provider,
        )

    assert metrics.get_metrics()["total_requests"] == 0


def test_invalid_failure_provider_does_not_change_metrics(metrics):
    with pytest.raises(ValueError):
        metrics.record_failure(provider=" ")

    assert metrics.get_metrics()["total_requests"] == 0
