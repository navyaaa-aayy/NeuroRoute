
import math
from dataclasses import dataclass

from backend.inference.model_registry import ModelProfile


@dataclass(frozen=True)
class CostEstimate:
    input_tokens: int
    expected_output_tokens: int
    estimated_input_cost_usd: float
    estimated_output_cost_usd: float
    total_estimated_cost_usd: float


class CostEstimator:
    """
    Estimates inference cost using model-specific token pricing.

    Pricing is expressed per 1,000 tokens.
    """

    DEFAULT_OUTPUT_TOKENS = {
        "economy": 256,
        "balanced": 512,
        "premium": 1024,
    }

    @staticmethod
    def estimate_input_tokens(prompt: str) -> int:
        """Estimate token count using approximately four characters per token."""
        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string.")

        if not prompt.strip():
            return 0

        return max(1, (len(prompt) + 3) // 4)

    def estimate(
        self,
        model: ModelProfile,
        prompt: str,
        quality_level: str = "balanced",
        expected_output_tokens: int | None = None,
    ) -> CostEstimate:
        if not isinstance(quality_level, str) or not quality_level.strip():
            raise ValueError("Quality level must be a non-empty string.")

        if expected_output_tokens is None:
            expected_output_tokens = self.DEFAULT_OUTPUT_TOKENS.get(
                quality_level.casefold(),
                512,
            )

        if (
            isinstance(expected_output_tokens, bool)
            or not isinstance(expected_output_tokens, int)
            or expected_output_tokens < 0
        ):
            raise ValueError(
                "Expected output tokens must be a non-negative integer."
            )

        input_tokens = self.estimate_input_tokens(prompt)

        input_price = model.input_cost_per_1k_tokens
        output_price = model.output_cost_per_1k_tokens

        for name, price in (
            ("Input", input_price),
            ("Output", output_price),
        ):
            if (
                isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not math.isfinite(price)
                or price < 0
            ):
                raise ValueError(
                    f"{name} token price must be finite and non-negative."
                )

        input_cost = (input_tokens / 1000) * input_price
        output_cost = (expected_output_tokens / 1000) * output_price

        return CostEstimate(
            input_tokens=input_tokens,
            expected_output_tokens=expected_output_tokens,
            estimated_input_cost_usd=round(input_cost, 8),
            estimated_output_cost_usd=round(output_cost, 8),
            total_estimated_cost_usd=round(input_cost + output_cost, 8),
        )
