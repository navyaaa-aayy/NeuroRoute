
from fastapi import APIRouter, HTTPException

from backend.core.complexity import ComplexityEstimator
from backend.inference.default_models import create_default_registry
from backend.orchestration.router import AdaptiveRouter
from backend.orchestration.routing_exceptions import (
    NoEligibleModelError,
)
from backend.schemas.request import InferenceRequest


router = APIRouter()

# Initialize routing components once when the application starts.
complexity_estimator = ComplexityEstimator()
model_registry = create_default_registry()
adaptive_router = AdaptiveRouter(model_registry)


@router.post(
    "/route",
    tags=["Intelligence"],
    summary="Select the best model for a request",
)
async def route_request(request: InferenceRequest):
    complexity = complexity_estimator.estimate(
        prompt=request.prompt,
        task_type=(
            request.task_type.value
            if request.task_type
            else None
        ),
    )

    try:
        decision = adaptive_router.route(
            request=request,
            complexity=complexity.level,
        )

    except NoEligibleModelError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "No eligible model found",
                "reasons": exc.reasons,
            },
        ) from exc

    return {
        "status": "routing_successful",
        "complexity": {
            "score": complexity.score,
            "level": complexity.level.value,
            "factors": complexity.factors,
            "signals": complexity.signals,
        },
        "routing": {
            "selected_model": decision.selected_model,
            "provider": decision.provider,
            "strategy": decision.strategy,
            "reason": decision.reason,
            "estimated_latency_ms": decision.estimated_latency_ms,
            "estimated_cost_usd": decision.estimated_cost_usd,
            "estimated_input_tokens": decision.estimated_input_tokens,
            "expected_output_tokens": decision.expected_output_tokens,
            "fallback_used": decision.fallback_used,
            "rejected_models": list(decision.rejected_models),
        },
        "execution": {
            "status": "not_executed",
            "message": (
                "Routing decision generated successfully. "
                "Actual model inference will be implemented "
                "in the execution layer."
            ),
        },
    }
