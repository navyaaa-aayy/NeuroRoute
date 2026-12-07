
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    prompt: str
    expected_answer: str | None = None
    category: str = "general"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("case_id", "prompt", "category"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if self.expected_answer is not None and not isinstance(
            self.expected_answer, str
        ):
            raise ValueError("expected_answer must be a string or None.")

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")


@dataclass(frozen=True)
class BenchmarkResult:
    case_id: str
    model_id: str
    provider: str | None
    success: bool
    execution_duration_ms: float
    input_tokens: int
    output_tokens: int
    tokens_per_second: float
    estimated_cost_usd: float
    quality_score: float | None = None
    error: str | None = None

    def __post_init__(self):
        for name in ("case_id", "model_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if self.provider is not None and (
            not isinstance(self.provider, str) or not self.provider.strip()
        ):
            raise ValueError("provider must be a non-empty string or None.")

        if not isinstance(self.success, bool):
            raise ValueError("success must be a boolean.")

        for name in (
            "execution_duration_ms",
            "tokens_per_second",
            "estimated_cost_usd",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative.")

        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")

        if self.quality_score is not None:
            if (
                isinstance(self.quality_score, bool)
                or not isinstance(self.quality_score, (int, float))
                or not math.isfinite(self.quality_score)
                or not 0 <= self.quality_score <= 1
            ):
                raise ValueError("quality_score must be between 0 and 1.")

        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("error must be a string or None.")


@dataclass(frozen=True)
class BenchmarkSummary:
    total_cases: int
    successful_cases: int
    failed_cases: int
    average_latency_ms: float
    total_tokens_per_second: float
    total_estimated_cost_usd: float
    average_quality_score: float | None
    results: tuple[BenchmarkResult, ...]

    def __post_init__(self):
        for name in ("total_cases", "successful_cases", "failed_cases"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")

        if self.successful_cases + self.failed_cases != self.total_cases:
            raise ValueError("Successful and failed counts must equal total_cases.")

        if not isinstance(self.results, tuple):
            raise ValueError("results must be a tuple.")

        if len(self.results) != self.total_cases:
            raise ValueError("Results length must equal total_cases.")

        if not all(isinstance(item, BenchmarkResult) for item in self.results):
            raise ValueError("Every result must be a BenchmarkResult.")

        for name in (
            "average_latency_ms",
            "total_tokens_per_second",
            "total_estimated_cost_usd",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative.")

        if self.average_quality_score is not None:
            if (
                isinstance(self.average_quality_score, bool)
                or not isinstance(self.average_quality_score, (int, float))
                or not math.isfinite(self.average_quality_score)
                or not 0 <= self.average_quality_score <= 1
            ):
                raise ValueError(
                    "average_quality_score must be between 0 and 1."
                )
