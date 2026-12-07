from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.schemas.request import QualityLevel


class BenchmarkCaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique identifier for this benchmark case.",
    )

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Prompt to execute against the selected models.",
    )

    expected_answer: str | None = Field(
        default=None,
        max_length=20000,
        description="Optional reference answer used to evaluate quality.",
    )

    category: str = Field(
        default="general",
        min_length=1,
        max_length=100,
    )

    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_non_whitespace_fields(self):
        for name in ("case_id", "prompt", "category"):
            if not getattr(self, name).strip():
                raise ValueError(
                    f"{name} cannot contain only whitespace."
                )

        return self


class BenchmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[BenchmarkCaseRequest] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Benchmark test cases to execute.",
    )

    model_ids: list[str] | None = Field(
        default=None,
        max_length=4,
        description=(
            "Model IDs to benchmark. If omitted, all available "
            "models are selected."
        ),
    )

    quality_level: QualityLevel = QualityLevel.BALANCED

    @model_validator(mode="after")
    def validate_benchmark_request(self):
        case_ids = [case.case_id for case in self.cases]

        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Duplicate benchmark case IDs are not allowed.")

        if self.model_ids is not None:
            if not self.model_ids:
                raise ValueError(
                    "model_ids cannot be an empty list."
                )

            for model_id in self.model_ids:
                if not model_id.strip():
                    raise ValueError(
                        "Model IDs cannot contain only whitespace."
                    )

            if len(self.model_ids) != len(set(self.model_ids)):
                raise ValueError(
                    "Duplicate model IDs are not allowed."
                )

            if len(self.cases) * len(self.model_ids) > 100:
                raise ValueError(
                    "A benchmark request cannot exceed 100 executions."
                )

        return self
