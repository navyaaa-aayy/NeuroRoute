
import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.api.routes import infer
from backend.api.routes.tools import (
    get_client_identifier,
    verify_tool_api_key,
)
from backend.benchmarking.models import BenchmarkCase
from backend.benchmarking.service import BenchmarkService
from backend.core.rate_limiter import RateLimiter
from backend.database import DatabaseRepository, get_db
from backend.schemas.benchmark import BenchmarkRequest


logger = logging.getLogger("neuroroute.api.benchmark")

router = APIRouter(
    prefix="/benchmark",
    tags=["Benchmarking"],
)

benchmark_rate_limiter = RateLimiter(
    max_requests=5,
    window_seconds=60,
)

benchmark_service = BenchmarkService(
    model_registry=infer.model_registry,
    execution_service=infer.execution_service,
)


def enforce_benchmark_rate_limit(request: Request) -> None:
    client_id = get_client_identifier(request)

    if not benchmark_rate_limiter.is_allowed(client_id):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Benchmark rate limit exceeded. Try again later.",
            headers={"Retry-After": "60"},
        )


def persist_benchmark_history(
    db: Session,
    *,
    summary,
    quality_level: str,
) -> int | None:
    """
    Persist a completed benchmark run and its individual results.

    Persistence failures are logged without exposing exception details
    and do not invalidate an otherwise successful benchmark execution.
    """

    try:
        run = DatabaseRepository.create_benchmark_run(
            db,
            summary=summary,
            quality_level=quality_level,
        )

        logger.info(
            "benchmark_history_saved",
            extra={
                "benchmark_run_id": run.id,
                "total_cases": summary.total_cases,
                "successful_cases": summary.successful_cases,
                "failed_cases": summary.failed_cases,
            },
        )

        return run.id

    except Exception as exc:
        try:
            db.rollback()
        except Exception as rollback_exc:
            logger.error(
                "benchmark_history_rollback_failed",
                extra={
                    "error_type": type(rollback_exc).__name__,
                },
            )

        logger.error(
            "benchmark_history_persistence_failed",
            extra={
                "error_type": type(exc).__name__,
            },
        )

        return None


@router.post(
    "/run",
    dependencies=[
        Depends(verify_tool_api_key),
        Depends(enforce_benchmark_rate_limit),
    ],
    summary="Run model benchmarks",
    response_description="Benchmark results and aggregate metrics.",
)
async def run_benchmark(
    request: BenchmarkRequest,
    db: Session = Depends(get_db),
):
    cases = [
        BenchmarkCase(
            case_id=case.case_id,
            prompt=case.prompt,
            expected_answer=case.expected_answer,
            category=case.category,
            metadata=case.metadata,
        )
        for case in request.cases
    ]

    try:
        summary = await benchmark_service.benchmark_cases(
            cases=cases,
            model_ids=request.model_ids,
            quality_level=request.quality_level,
        )

    except ValueError as exc:
        logger.warning(
            "benchmark_request_validation_failed",
            extra={
                "error_type": type(exc).__name__,
            },
        )

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid benchmark request.",
        ) from exc

    except Exception as exc:
        logger.error(
            "benchmark_execution_failed",
            extra={
                "error_type": type(exc).__name__,
            },
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Benchmark execution failed unexpectedly.",
        ) from exc

    quality_level = getattr(
        request.quality_level,
        "value",
        request.quality_level,
    )

    benchmark_run_id = persist_benchmark_history(
        db,
        summary=summary,
        quality_level=quality_level,
    )

    logger.info(
        "benchmark_api_request_completed",
        extra={
            "benchmark_run_id": benchmark_run_id,
            "total_cases": summary.total_cases,
            "successful_cases": summary.successful_cases,
            "failed_cases": summary.failed_cases,
        },
    )

    return {
        "status": "completed",
        "benchmark_run_id": benchmark_run_id,
        "history_persisted": benchmark_run_id is not None,
        "summary": {
            "total_cases": summary.total_cases,
            "successful_cases": summary.successful_cases,
            "failed_cases": summary.failed_cases,
            "average_latency_ms": summary.average_latency_ms,
            "total_tokens_per_second": summary.total_tokens_per_second,
            "total_estimated_cost_usd": (
                summary.total_estimated_cost_usd
            ),
            "average_quality_score": summary.average_quality_score,
        },
        "results": [
            {
                "case_id": result.case_id,
                "model_id": result.model_id,
                "provider": result.provider,
                "success": result.success,
                "execution_duration_ms": (
                    result.execution_duration_ms
                ),
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "tokens_per_second": result.tokens_per_second,
                "estimated_cost_usd": result.estimated_cost_usd,
                "quality_score": result.quality_score,
                "error": result.error,
            }
            for result in summary.results
        ],
    }
