
import pytest

from backend.core.complexity import ComplexityLevel
from backend.inference.model_registry import (
    ModelCapability,
    ModelProfile,
    ModelRegistry,
)
from backend.orchestration.router import AdaptiveRouter
from backend.schemas.request import InferenceRequest


@pytest.fixture
def multi_model_registry():
    registry = ModelRegistry()

    registry.register(
        ModelProfile(
            model_id="budget-model",
            provider="local",
            display_name="Budget Model",
            capabilities=frozenset({
                ModelCapability.GENERAL,
                ModelCapability.REASONING,
            }),
            input_cost_per_1k_tokens=0.001,
            output_cost_per_1k_tokens=0.001,
            estimated_latency_ms=500,
            max_context_tokens=8192,
            quality_score=0.70,
        )
    )

    registry.register(
        ModelProfile(
            model_id="balanced-model",
            provider="local",
            display_name="Balanced Model",
            capabilities=frozenset({
                ModelCapability.GENERAL,
                ModelCapability.REASONING,
            }),
            input_cost_per_1k_tokens=0.005,
            output_cost_per_1k_tokens=0.005,
            estimated_latency_ms=300,
            max_context_tokens=16384,
            quality_score=0.90,
        )
    )

    registry.register(
        ModelProfile(
            model_id="premium-model",
            provider="cloud",
            display_name="Premium Model",
            capabilities=frozenset({
                ModelCapability.GENERAL,
                ModelCapability.REASONING,
            }),
            input_cost_per_1k_tokens=0.01,
            output_cost_per_1k_tokens=0.01,
            estimated_latency_ms=200,
            max_context_tokens=32768,
            quality_score=0.99,
        )
    )

    return registry


def test_economy_prefers_lowest_estimated_cost(
    multi_model_registry,
):
    router = AdaptiveRouter(multi_model_registry)

    request = InferenceRequest(
        prompt="Explain artificial intelligence.",
        quality_level="economy",
    )

    decision = router.route(
        request,
        ComplexityLevel.LOW,
    )

    assert decision.selected_model == "budget-model"


def test_balanced_prefers_lowest_cost_before_quality(
    multi_model_registry,
):
    router = AdaptiveRouter(multi_model_registry)

    request = InferenceRequest(
        prompt="Explain artificial intelligence.",
        quality_level="balanced",
    )

    decision = router.route(
        request,
        ComplexityLevel.MEDIUM,
    )

    assert decision.selected_model == "budget-model"


def test_premium_excludes_models_below_quality_threshold(
    multi_model_registry,
):
    router = AdaptiveRouter(multi_model_registry)

    request = InferenceRequest(
        prompt="Explain artificial intelligence.",
        quality_level="premium",
    )

    decision = router.route(
        request,
        ComplexityLevel.LOW,
    )

    assert decision.selected_model == "balanced-model"
    assert "budget-model" in decision.rejected_models


def test_premium_high_complexity_prefers_highest_quality(
    multi_model_registry,
):
    router = AdaptiveRouter(multi_model_registry)

    request = InferenceRequest(
        prompt="Analyze a distributed architecture.",
        task_type="reasoning",
        quality_level="premium",
    )

    decision = router.route(
        request,
        ComplexityLevel.HIGH,
    )

    assert decision.selected_model == "premium-model"


def test_high_complexity_prefers_quality_over_cost(
    multi_model_registry,
):
    router = AdaptiveRouter(multi_model_registry)

    request = InferenceRequest(
        prompt="Explain artificial intelligence.",
        quality_level="economy",
    )

    decision = router.route(
        request,
        ComplexityLevel.HIGH,
    )

    assert decision.selected_model == "premium-model"


def test_router_rejects_models_exceeding_latency_budget(
    multi_model_registry,
):
    router = AdaptiveRouter(multi_model_registry)

    request = InferenceRequest(
        prompt="Explain artificial intelligence.",
        quality_level="economy",
        max_latency_ms=250,
    )

    decision = router.route(
        request,
        ComplexityLevel.LOW,
    )

    assert decision.selected_model == "premium-model"
    assert "budget-model" in decision.rejected_models
    assert "balanced-model" in decision.rejected_models
