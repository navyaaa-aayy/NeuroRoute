
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class TaskType(str, Enum):
    GENERAL = "general"
    REASONING = "reasoning"
    CODING = "coding"
    KNOWLEDGE = "knowledge"
    SUMMARIZATION = "summarization"


class QualityLevel(str, Enum):
    ECONOMY = "economy"
    BALANCED = "balanced"
    PREMIUM = "premium"


class InferenceRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="User's input prompt",
    )

    task_type: Optional[TaskType] = Field(
        default=None,
        description="Optional task hint",
    )

    quality_level: QualityLevel = QualityLevel.BALANCED

    max_latency_ms: int = Field(
        default=10000,
        ge=100,
        le=120000,
    )

    max_cost_usd: float = Field(
        default=0.05,
        gt=0,
        le=10,
    )

    use_retrieval: Optional[bool] = None

    require_verification: bool = True

    @model_validator(mode="after")
    def validate_prompt(self):
        if not self.prompt.strip():
            raise ValueError("Prompt cannot contain only whitespace")
        return self
