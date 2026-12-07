
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.benchmarking.models import BenchmarkSummary
from backend.database.models import (
    BenchmarkResultRecord,
    BenchmarkRun,
    InferenceRecord,
)


class DatabaseRepository:
    """Database operations for inference and benchmark history."""

    @staticmethod
    def create_inference_record(
        db: Session,
        *,
        prompt: str,
        selected_model: str,
        answer: str | None = None,
        provider: str | None = None,
        quality_level: str = "balanced",
        success: bool = True,
        execution_duration_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        fallback_used: bool = False,
        error: str | None = None,
    ) -> InferenceRecord:
        """Save an inference execution record."""

        record = InferenceRecord(
            prompt=prompt,
            answer=answer,
            selected_model=selected_model,
            provider=provider,
            quality_level=quality_level,
            success=success,
            execution_duration_ms=execution_duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            fallback_used=fallback_used,
            error=error,
        )

        try:
            db.add(record)
            db.commit()
            db.refresh(record)
            return record
        except Exception:
            db.rollback()
            raise

    @staticmethod
    def get_inference_record(
        db: Session,
        record_id: int,
    ) -> InferenceRecord | None:
        """Retrieve one inference record by its ID."""

        return db.get(InferenceRecord, record_id)

    @staticmethod
    def list_inference_records(
        db: Session,
        *,
        limit: int = 50,
        offset: int = 0,
        model_id: str | None = None,
    ) -> list[InferenceRecord]:
        """Retrieve inference records with optional model filtering."""

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise ValueError("limit must be an integer.")

        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")

        if not isinstance(offset, int) or isinstance(offset, bool):
            raise ValueError("offset must be an integer.")

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        statement = select(InferenceRecord)

        if model_id is not None:
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("model_id must be a non-empty string.")

            statement = statement.where(
                InferenceRecord.selected_model == model_id
            )

        statement = (
            statement
            .order_by(InferenceRecord.created_at.desc(), InferenceRecord.id.desc())
            .offset(offset)
            .limit(limit)
        )

        return list(db.scalars(statement).all())

    @staticmethod
    def create_benchmark_run(
        db: Session,
        *,
        summary: BenchmarkSummary,
        quality_level: str = "balanced",
    ) -> BenchmarkRun:
        """Save a benchmark summary and all its individual results."""

        if not isinstance(summary, BenchmarkSummary):
            raise ValueError("summary must be a BenchmarkSummary instance.")

        if not isinstance(quality_level, str) or not quality_level.strip():
            raise ValueError("quality_level must be a non-empty string.")

        run = BenchmarkRun(
            status="completed",
            quality_level=quality_level,
            total_cases=summary.total_cases,
            successful_cases=summary.successful_cases,
            failed_cases=summary.failed_cases,
            average_latency_ms=summary.average_latency_ms,
            total_tokens_per_second=summary.total_tokens_per_second,
            total_estimated_cost_usd=summary.total_estimated_cost_usd,
            average_quality_score=summary.average_quality_score,
        )

        for result in summary.results:
            run.results.append(
                BenchmarkResultRecord(
                    case_id=result.case_id,
                    model_id=result.model_id,
                    provider=result.provider,
                    success=result.success,
                    execution_duration_ms=result.execution_duration_ms,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    tokens_per_second=result.tokens_per_second,
                    estimated_cost_usd=result.estimated_cost_usd,
                    quality_score=result.quality_score,
                    error=result.error,
                )
            )

        try:
            db.add(run)
            db.commit()
            db.refresh(run)
            return run
        except Exception:
            db.rollback()
            raise

    @staticmethod
    def get_benchmark_run(
        db: Session,
        run_id: int,
    ) -> BenchmarkRun | None:
        """Retrieve a benchmark run including its individual results."""

        statement = (
            select(BenchmarkRun)
            .options(selectinload(BenchmarkRun.results))
            .where(BenchmarkRun.id == run_id)
        )

        return db.scalars(statement).first()

    @staticmethod
    def list_benchmark_runs(
        db: Session,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[BenchmarkRun]:
        """Retrieve recent benchmark runs."""

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise ValueError("limit must be an integer.")

        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")

        if not isinstance(offset, int) or isinstance(offset, bool):
            raise ValueError("offset must be an integer.")

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        statement = (
            select(BenchmarkRun)
            .options(selectinload(BenchmarkRun.results))
            .order_by(BenchmarkRun.created_at.desc(), BenchmarkRun.id.desc())
            .offset(offset)
            .limit(limit)
        )

        return list(db.scalars(statement).all())


__all__ = ["DatabaseRepository"]
