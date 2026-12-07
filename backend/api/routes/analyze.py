
from fastapi import APIRouter

from backend.core.complexity import ComplexityEstimator
from backend.schemas.request import InferenceRequest

router = APIRouter()
estimator = ComplexityEstimator()


@router.post("/analyze", summary="Analyze request complexity")
async def analyze_request(request: InferenceRequest):
    result = estimator.estimate(
        prompt=request.prompt,
        task_type=(
            request.task_type.value
            if request.task_type
            else None
        ),
    )

    return {
        "complexity_score": result.score,
        "complexity_level": result.level.value,
        "detected_factors": result.factors,
        "signals": result.signals,
        "recommended_quality": request.quality_level.value,
        "request_constraints": {
            "max_latency_ms": request.max_latency_ms,
            "max_cost_usd": request.max_cost_usd,
            "require_verification": request.require_verification,
        },
    }
