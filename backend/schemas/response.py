
from typing import Optional

from pydantic import BaseModel, Field


class UsageMetrics(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ExecutionMetrics(BaseModel):
    latency_ms: float = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0, ge=0)
    verification_passed: Optional[bool] = None


class InferenceResponse(BaseModel):
    request_id: str
    status: str
    answer: str

    selected_model: Optional[str] = None
    selected_provider: Optional[str] = None
    routing_strategy: Optional[str] = None

    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    execution: ExecutionMetrics = Field(
        default_factory=ExecutionMetrics
    )
