
from datetime import datetime, timezone

from fastapi import APIRouter

from backend.observability.metrics import inference_metrics


router = APIRouter()


@router.get("/health", summary="Check API health")
async def health_check():
    return {
        "status": "healthy",
        "service": "NeuroRoute",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get(
    "/metrics",
    summary="Get inference observability metrics",
)
async def get_inference_metrics():
    """Return aggregated inference execution metrics."""

    return inference_metrics.get_metrics()
