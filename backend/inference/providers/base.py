
import math
from dataclasses import dataclass
from typing import Protocol


class ProviderError(Exception):
    """Base exception for inference provider failures."""

    def __init__(
        self,
        message: str,
        retryable: bool = True,
        status_code: int | None = None,
    ):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Provider error message cannot be empty.")

        if not isinstance(retryable, bool):
            raise ValueError("retryable must be a boolean.")

        if (
            status_code is not None
            and (
                isinstance(status_code, bool)
                or not isinstance(status_code, int)
                or not 100 <= status_code <= 599
            )
        ):
            raise ValueError(
                "status_code must be an HTTP status code between 100 and 599."
            )

        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(frozen=True)
class GenerationResult:
    """Provider-independent inference generation result."""

    model: str
    response: str
    input_tokens: int
    output_tokens: int
    total_duration_ms: float
    load_duration_ms: float = 0.0

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model cannot be empty.")

        if not isinstance(self.response, str):
            raise ValueError("response must be a string.")

        for field_name in ("input_tokens", "output_tokens"):
            value = getattr(self, field_name)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a non-negative integer."
                )

        for field_name in ("total_duration_ms", "load_duration_ms"):
            value = getattr(self, field_name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a finite, non-negative number."
                )


class InferenceProvider(Protocol):
    """Contract implemented by all inference providers."""

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Generate a response using the configured model."""
        ...
