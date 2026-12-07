
from fastapi import APIRouter, Query

from backend.inference.default_models import create_default_registry
from backend.inference.model_registry import ModelCapability


router = APIRouter()

# Initialize the model registry once when the application loads.
model_registry = create_default_registry()


@router.get(
    "/models",
    tags=["Model Registry"],
    summary="List registered inference models",
)
async def list_models(
    provider: str | None = Query(default=None, min_length=1),
    available: bool | None = None,
    capability: ModelCapability | None = None,
):
    models = model_registry.list_models()

    if provider:
        normalized_provider = provider.strip().lower()
        models = [
            model
            for model in models
            if model.provider.lower() == normalized_provider
        ]

    if available is not None:
        models = [
            model
            for model in models
            if model.is_available is available
        ]

    if capability is not None:
        models = [
            model
            for model in models
            if capability in model.capabilities
        ]

    model_data = [
        {
            "model_id": model.model_id,
            "display_name": model.display_name,
            "provider": model.provider,
            "capabilities": sorted(
                capability.value
                for capability in model.capabilities
            ),
            "input_cost_per_1k_tokens": (
                model.input_cost_per_1k_tokens
            ),
            "output_cost_per_1k_tokens": (
                model.output_cost_per_1k_tokens
            ),
            "estimated_latency_ms": model.estimated_latency_ms,
            "max_context_tokens": model.max_context_tokens,
            "quality_score": model.quality_score,
            "is_available": model.is_available,
        }
        for model in models
    ]

    return {
        "status": "success",
        "total_models": len(model_data),
        "available_models": sum(
            model["is_available"] for model in model_data
        ),
        "unavailable_models": sum(
            not model["is_available"] for model in model_data
        ),
        "models": model_data,
    }
