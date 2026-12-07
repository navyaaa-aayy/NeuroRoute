
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.api.routes.tools import verify_tool_api_key
from backend.database import DatabaseRepository, get_db


router = APIRouter(
    prefix="/history",
    tags=["History"],
    dependencies=[Depends(verify_tool_api_key)],
)


def _serialize_inference(record):
    return {
        "id": record.id,
        "prompt": record.prompt,
        "answer": record.answer,
        "selected_model": record.selected_model,
        "provider": record.provider,
        "quality_level": record.quality_level,
        "success": record.success,
        "execution_duration_ms": record.execution_duration_ms,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "fallback_used": record.fallback_used,
        "error": record.error,
        "created_at": (
            record.created_at.isoformat()
            if record.created_at
            else None
        ),
    }


def _serialize_benchmark_result(result):
    return {
        "id": result.id,
        "case_id": result.case_id,
        "model_id": result.model_id,
        "provider": result.provider,
        "success": result.success,
        "execution_duration_ms": result.execution_duration_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "tokens_per_second": result.tokens_per_second,
        "estimated_cost_usd": result.estimated_cost_usd,
        "quality_score": result.quality_score,
        "error": result.error,
        "created_at": (
            result.created_at.isoformat()
            if result.created_at
            else None
        ),
    }


def _serialize_benchmark_run(run):
    return {
        "id": run.id,
        "status": run.status,
        "quality_level": run.quality_level,
        "total_cases": run.total_cases,
        "successful_cases": run.successful_cases,
        "failed_cases": run.failed_cases,
        "average_latency_ms": run.average_latency_ms,
        "total_tokens_per_second": run.total_tokens_per_second,
        "total_estimated_cost_usd": run.total_estimated_cost_usd,
        "average_quality_score": run.average_quality_score,
        "created_at": (
            run.created_at.isoformat()
            if run.created_at
            else None
        ),
        "results": [
            _serialize_benchmark_result(result)
            for result in run.results
        ],
    }


@router.get(
    "/inferences",
    summary="List inference execution history",
)
async def list_inference_history(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    model_id: str | None = Query(default=None, min_length=1, max_length=128),
    db: Session = Depends(get_db),
):
    records = DatabaseRepository.list_inference_records(
        db,
        limit=limit,
        offset=offset,
        model_id=model_id,
    )

    return {
        "total_returned": len(records),
        "limit": limit,
        "offset": offset,
        "records": [
            _serialize_inference(record)
            for record in records
        ],
    }


@router.get(
    "/inferences/{record_id}",
    summary="Get an inference history record",
)
async def get_inference_history(
    record_id: int,
    db: Session = Depends(get_db),
):
    record = DatabaseRepository.get_inference_record(
        db,
        record_id,
    )

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Inference history record not found.",
        )

    return _serialize_inference(record)


@router.get(
    "/benchmarks",
    summary="List benchmark execution history",
)
async def list_benchmark_history(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    runs = DatabaseRepository.list_benchmark_runs(
        db,
        limit=limit,
        offset=offset,
    )

    return {
        "total_returned": len(runs),
        "limit": limit,
        "offset": offset,
        "runs": [
            _serialize_benchmark_run(run)
            for run in runs
        ],
    }


@router.get(
    "/benchmarks/{run_id}",
    summary="Get a benchmark run and its results",
)
async def get_benchmark_history(
    run_id: int,
    db: Session = Depends(get_db),
):
    run = DatabaseRepository.get_benchmark_run(
        db,
        run_id,
    )

    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark history record not found.",
        )

    return _serialize_benchmark_run(run)
