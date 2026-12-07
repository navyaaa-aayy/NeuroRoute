
from dataclasses import replace

import pytest

from backend.core.complexity import ComplexityLevel
from backend.inference.default_models import create_default_registry
from backend.orchestration.router import AdaptiveRouter
from backend.orchestration.routing_exceptions import (
    NoEligibleModelError,
)
from backend.schemas.request import InferenceRequest


def test_router_selects_alternative_when_preferred_model_unavailable():
    registry = create_default_registry()

    advanced = registry.get("advanced-openai")

    registry._models["advanced-openai"] = replace(
        advanced,
        is_available=False,
    )

    router = AdaptiveRouter(registry)

    request = InferenceRequest(
        prompt="Explain artificial intelligence.",
        task_type="reasoning",
        quality_level="balanced",
    )

    decision = router.route(
        request,
        ComplexityLevel.HIGH,
    )

    assert decision.selected_model == "balanced-local"
    assert "advanced-openai" in decision.rejected_models


def test_router_reports_no_available_models():
    registry = create_default_registry()

    for model_id, model in list(registry._models.items()):
        registry._models[model_id] = replace(
            model,
            is_available=False,
        )

    router = AdaptiveRouter(registry)

    request = InferenceRequest(
        prompt="Hello",
        quality_level="economy",
    )

    with pytest.raises(NoEligibleModelError):
        router.route(
            request,
            ComplexityLevel.LOW,
        )


def test_router_does_not_mark_fallback_when_only_available_model_is_selected():
    registry = create_default_registry()
    router = AdaptiveRouter(registry)

    request = InferenceRequest(
        prompt="Hello",
        quality_level="economy",
    )

    decision = router.route(
        request,
        ComplexityLevel.LOW,
    )

    assert decision.selected_model == "balanced-local"
    assert decision.fallback_used is False
    assert "economy-local" in decision.rejected_models
