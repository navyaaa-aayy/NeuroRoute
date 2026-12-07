
import pytest

from backend.core.complexity import ComplexityLevel
from backend.inference.default_models import create_default_registry
from backend.orchestration.router import AdaptiveRouter
from backend.orchestration.routing_exceptions import (
    NoEligibleModelError,
)
from backend.schemas.request import InferenceRequest


@pytest.fixture
def router():
    registry = create_default_registry()
    return AdaptiveRouter(registry)


def test_simple_request_selects_available_model(router):
    request = InferenceRequest(
        prompt="Hello, how are you?",
        quality_level="economy",
    )

    decision = router.route(
        request,
        ComplexityLevel.LOW,
    )

    # economy-local has no configured runtime.
    # balanced-local is the only currently available model.
    assert decision.selected_model == "balanced-local"


def test_coding_request_selects_capable_model(router):
    request = InferenceRequest(
        prompt="Write a Python sorting function.",
        task_type="coding",
        quality_level="balanced",
    )

    decision = router.route(
        request,
        ComplexityLevel.MEDIUM,
    )

    assert decision.selected_model == "balanced-local"


def test_high_complexity_premium_request_has_no_eligible_model(router):
    request = InferenceRequest(
        prompt="Compare distributed system architectures.",
        task_type="reasoning",
        quality_level="premium",
    )

    # advanced-cloud is unavailable, and balanced-local
    # does not meet the premium quality threshold.
    with pytest.raises(NoEligibleModelError):
        router.route(
            request,
            ComplexityLevel.HIGH,
        )


def test_latency_constraint_is_enforced(router):
    request = InferenceRequest(
        prompt="Explain Python.",
        max_latency_ms=1000,
        quality_level="balanced",
    )

    with pytest.raises(NoEligibleModelError):
        router.route(
            request,
            ComplexityLevel.LOW,
        )


def test_cost_constraint_is_enforced(router):
    request = InferenceRequest(
        prompt="Explain artificial intelligence.",
        max_cost_usd=0.001,
        quality_level="premium",
    )

    with pytest.raises(NoEligibleModelError):
        router.route(
            request,
            ComplexityLevel.HIGH,
        )


def test_routing_decision_contains_metadata(router):
    request = InferenceRequest(
        prompt="Summarize this paragraph.",
        task_type="summarization",
        quality_level="balanced",
    )

    decision = router.route(
        request,
        ComplexityLevel.LOW,
    )

    assert decision.selected_model == "balanced-local"
    assert decision.provider
    assert decision.strategy
    assert decision.reason
    assert decision.estimated_latency_ms > 0
    assert decision.estimated_cost_usd >= 0
    assert decision.estimated_input_tokens > 0
    assert decision.expected_output_tokens > 0
    assert isinstance(decision.fallback_used, bool)
    assert isinstance(decision.rejected_models, tuple)
