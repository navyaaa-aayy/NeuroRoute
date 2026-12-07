
import math
import time

import httpx

from backend.core.config import settings
from backend.inference.providers.base import (
    GenerationResult,
    ProviderError,
)


class AnthropicProviderError(ProviderError):
    """Raised when Anthropic inference fails."""


class AnthropicProvider:
    """Anthropic Messages API inference provider."""

    API_VERSION = "2023-06-01"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
    ):
        configured_key = (
            settings.ANTHROPIC_API_KEY.get_secret_value()
            if settings.ANTHROPIC_API_KEY is not None
            else None
        )

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                "timeout_seconds must be a positive finite number."
            )

        self.api_key = api_key or configured_key
        self.base_url = (
            base_url or settings.ANTHROPIC_BASE_URL
        ).rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Generate a response using the Anthropic Messages API."""

        if not self.api_key or not self.api_key.strip():
            raise AnthropicProviderError(
                "Anthropic API key is not configured.",
                retryable=False,
            )

        if not isinstance(prompt, str) or not prompt.strip():
            raise AnthropicProviderError(
                "Prompt must be a non-empty string.",
                retryable=False,
            )

        if not isinstance(model, str) or not model.strip():
            raise AnthropicProviderError(
                "Model name must be a non-empty string.",
                retryable=False,
            )

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise AnthropicProviderError(
                "max_tokens must be a positive integer.",
                retryable=False,
            )

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0.0 <= temperature <= 1.0
        ):
            raise AnthropicProviderError(
                "temperature must be a finite number between 0 and 1.",
                retryable=False,
            )

        endpoint = f"{self.base_url}/v1/messages"

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.API_VERSION,
            "content-type": "application/json",
        }

        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        }

        started_at = time.perf_counter()

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds
            ) as client:
                response = await client.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()

        except httpx.ConnectError as exc:
            raise AnthropicProviderError(
                "Cannot connect to Anthropic API.",
                retryable=True,
            ) from exc

        except httpx.TimeoutException as exc:
            raise AnthropicProviderError(
                "Anthropic API request timed out.",
                retryable=True,
            ) from exc

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code

            retryable = (
                status_code in {408, 409, 429}
                or status_code >= 500
            )

            raise AnthropicProviderError(
                f"Anthropic API returned HTTP {status_code}.",
                retryable=retryable,
                status_code=status_code,
            ) from exc

        except httpx.RequestError as exc:
            raise AnthropicProviderError(
                "Anthropic API request failed.",
                retryable=True,
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise AnthropicProviderError(
                "Anthropic API returned invalid JSON.",
                retryable=False,
                status_code=response.status_code,
            ) from exc

        if not isinstance(data, dict):
            raise AnthropicProviderError(
                "Anthropic API returned an invalid response format.",
                retryable=False,
            )

        if data.get("stop_reason") == "error":
            raise AnthropicProviderError(
                "Anthropic generation failed.",
                retryable=False,
            )

        content_items = data.get("content")

        if not isinstance(content_items, list):
            raise AnthropicProviderError(
                "Anthropic API returned an invalid content format.",
                retryable=False,
            )

        text_parts = []

        for item in content_items:
            if not isinstance(item, dict):
                raise AnthropicProviderError(
                    "Anthropic API returned a malformed content block.",
                    retryable=False,
                )

            if item.get("type") == "text":
                text = item.get("text")

                if not isinstance(text, str):
                    raise AnthropicProviderError(
                        "Anthropic API returned an invalid text block.",
                        retryable=False,
                    )

                text_parts.append(text)

        generated_text = "".join(text_parts).strip()

        if not generated_text:
            raise AnthropicProviderError(
                "Anthropic API returned an empty or invalid response.",
                retryable=False,
            )

        usage = data.get("usage")

        if not isinstance(usage, dict):
            raise AnthropicProviderError(
                "Anthropic API returned invalid token usage.",
                retryable=False,
            )

        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")

        if (
            not isinstance(input_tokens, int)
            or isinstance(input_tokens, bool)
            or input_tokens < 0
            or not isinstance(output_tokens, int)
            or isinstance(output_tokens, bool)
            or output_tokens < 0
        ):
            raise AnthropicProviderError(
                "Anthropic API returned invalid token usage.",
                retryable=False,
            )

        response_model = data.get("model", model)

        if (
            not isinstance(response_model, str)
            or not response_model.strip()
        ):
            raise AnthropicProviderError(
                "Anthropic API returned an invalid model name.",
                retryable=False,
            )

        total_duration_ms = round(
            (time.perf_counter() - started_at) * 1000,
            3,
        )

        return GenerationResult(
            model=response_model,
            response=generated_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_duration_ms=total_duration_ms,
            load_duration_ms=0.0,
        )
