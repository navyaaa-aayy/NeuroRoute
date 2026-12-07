
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class EvaluationCase:
    """A single inference evaluation example."""

    case_id: str
    prompt: str
    expected_answer: str
    category: str = "general"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be a non-empty string.")

        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        if (
            not isinstance(self.expected_answer, str)
            or not self.expected_answer.strip()
        ):
            raise ValueError("expected_answer must be a non-empty string.")

        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("category must be a non-empty string.")

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")


@dataclass(frozen=True)
class EvaluationResult:
    """Evaluation outcome for one inference case."""

    case_id: str
    actual_answer: str
    relevance_score: float
    exact_match: bool
    passed: bool
    execution_duration_ms: float = 0.0
    provider: str | None = None
    error: str | None = None

    def __post_init__(self):
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be a non-empty string.")

        if not isinstance(self.actual_answer, str):
            raise ValueError("actual_answer must be a string.")

        if (
            isinstance(self.relevance_score, bool)
            or not isinstance(self.relevance_score, (int, float))
            or not math.isfinite(self.relevance_score)
            or not 0.0 <= self.relevance_score <= 1.0
        ):
            raise ValueError("relevance_score must be between 0.0 and 1.0.")

        if not isinstance(self.exact_match, bool):
            raise ValueError("exact_match must be a boolean.")

        if not isinstance(self.passed, bool):
            raise ValueError("passed must be a boolean.")

        if (
            isinstance(self.execution_duration_ms, bool)
            or not isinstance(self.execution_duration_ms, (int, float))
            or not math.isfinite(self.execution_duration_ms)
            or self.execution_duration_ms < 0
        ):
            raise ValueError(
                "execution_duration_ms must be finite and non-negative."
            )

        if self.provider is not None and (
            not isinstance(self.provider, str) or not self.provider.strip()
        ):
            raise ValueError("provider must be None or a non-empty string.")

        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("error must be None or a string.")


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate statistics for a collection of evaluation results."""

    total_cases: int
    passed_cases: int
    failed_cases: int
    average_relevance_score: float
    exact_match_rate: float
    average_execution_duration_ms: float
    results: tuple[EvaluationResult, ...] = ()

    def __post_init__(self):
        for name in ("total_cases", "passed_cases", "failed_cases"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")

        if self.passed_cases + self.failed_cases != self.total_cases:
            raise ValueError(
                "passed_cases + failed_cases must equal total_cases."
            )

        for name in ("average_relevance_score", "exact_match_rate"):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} must be between 0.0 and 1.0.")

        if (
            isinstance(self.average_execution_duration_ms, bool)
            or not isinstance(self.average_execution_duration_ms, (int, float))
            or not math.isfinite(self.average_execution_duration_ms)
            or self.average_execution_duration_ms < 0
        ):
            raise ValueError(
                "average_execution_duration_ms must be finite and non-negative."
            )

        if not isinstance(self.results, tuple):
            raise ValueError("results must be a tuple.")

        if len(self.results) != self.total_cases:
            raise ValueError("results length must equal total_cases.")

        if any(not isinstance(item, EvaluationResult) for item in self.results):
            raise ValueError("results must contain EvaluationResult objects.")
