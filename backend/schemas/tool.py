
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ToolExecutionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(
        min_length=1,
        max_length=100,
        description="Name of the registered tool to execute.",
    )

    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments passed to the registered tool.",
    )

    @field_validator("tool_name")
    @classmethod
    def validate_tool_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Tool name cannot be empty.")

        return value


class ToolExecutionResponse(BaseModel):
    success: bool
    tool_name: str
    output: Any = None
    error: str | None = None
    error_type: str | None = None
    execution_time_ms: float = Field(default=0.0, ge=0)
