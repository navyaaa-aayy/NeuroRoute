
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base


class InferenceRecord(Base):
    """Stores the history of individual inference executions."""

    __tablename__ = "inference_records"

    __table_args__ = (
        Index("ix_inference_records_created_at", "created_at"),
        Index("ix_inference_records_model_id", "selected_model"),
        Index("ix_inference_records_provider", "provider"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    prompt: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    answer: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    selected_model: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    provider: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
    )

    quality_level: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="balanced",
    )

    success: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )

    execution_duration_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    input_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    output_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    fallback_used: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    error: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class BenchmarkRun(Base):
    """Stores aggregate information about a benchmark execution."""

    __tablename__ = "benchmark_runs"

    __table_args__ = (
        Index("ix_benchmark_runs_created_at", "created_at"),
        Index("ix_benchmark_runs_status", "status"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="completed",
    )

    quality_level: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="balanced",
    )

    total_cases: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    successful_cases: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    failed_cases: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    average_latency_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    total_tokens_per_second: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    total_estimated_cost_usd: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    average_quality_score: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    results: Mapped[list["BenchmarkResultRecord"]] = relationship(
        back_populates="benchmark_run",
        cascade="all, delete-orphan",
    )


class BenchmarkResultRecord(Base):
    """Stores an individual result from a benchmark execution."""

    __tablename__ = "benchmark_result_records"

    __table_args__ = (
        Index("ix_benchmark_results_model_id", "model_id"),
        Index("ix_benchmark_results_case_id", "case_id"),
        Index("ix_benchmark_results_success", "success"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    benchmark_run_id: Mapped[int] = mapped_column(
        ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
        nullable=False,
    )

    case_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    model_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    provider: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
    )

    success: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    execution_duration_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    input_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    output_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    tokens_per_second: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    estimated_cost_usd: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    quality_score: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
    )

    error: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    benchmark_run: Mapped["BenchmarkRun"] = relationship(
        back_populates="results",
    )


__all__ = [
    "InferenceRecord",
    "BenchmarkRun",
    "BenchmarkResultRecord",
]
