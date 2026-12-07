
import math
import time

import httpx

from backend.core.config import settings
from backend.inference.providers.base import (
    GenerationResult,
    ProviderError,
)


class OpenAIProviderError(ProviderError):
    """Raised when OpenAI inference fails."""


class OpenAIProvider:
    """OpenAI Responses API inference provider."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
    ):
        configured_key = (
            settings.OPENAI_API_KEY.get_secret_value()
            if settings.OPENAI_API_KEY is not None
            else None
        )

        self.api_key = api_key or configured_key
        self.base_url = (
            base_url or settings.OPENAI_BASE_URL
        ).rstrip("/")

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                "timeout_seconds must be a finite positive number."
            )

        self.timeout_seconds = float(timeout_seconds)

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Generate a response using the OpenAI Responses API."""

        if not self.api_key:
            raise OpenAIProviderError(
                "OpenAI API key is not configured.",
                retryable=False,
            )

        if not isinstance(prompt, str) or not prompt.strip():
            raise OpenAIProviderError(
                "Prompt cannot be empty and must be a string.",
                retryable=False,
            )

        if not isinstance(model, str) or not model.strip():
            raise OpenAIProviderError(
                "Model name cannot be empty and must be a string.",
                retryable=False,
            )

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise OpenAIProviderError(
                "max_tokens must be a positive integer.",
                retryable=False,
            )

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0.0 <= temperature <= 2.0
        ):
            raise OpenAIProviderError(
                "temperature must be a finite number between 0 and 2.",
                retryable=False,
            )

        endpoint = f"{self.base_url}/responses"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model,
            "input": prompt,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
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
            raise OpenAIProviderError(
                "Cannot connect to OpenAI API.",
                retryable=True,
            ) from exc

        except httpx.TimeoutException as exc:
            raise OpenAIProviderError(
                "OpenAI API request timed out.",
                retryable=True,
            ) from exc

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code

            retryable = (
                status_code in {408, 409, 429}
                or status_code >= 500
            )

            raise OpenAIProviderError(
                f"OpenAI API returned HTTP {status_code}.",
                retryable=retryable,
                status_code=status_code,
            ) from exc

        except httpx.RequestError as exc:
            raise OpenAIProviderError(
                "OpenAI API request failed.",
                retryable=True,
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise OpenAIProviderError(
                "OpenAI API returned invalid JSON.",
                retryable=False,
                status_code=response.status_code,
            ) from exc

        if not isinstance(data, dict):
            raise OpenAIProviderError(
                "OpenAI API returned an invalid response format.",
                retryable=False,
                status_code=response.status_code,
            )

        if data.get("status") != "completed":
            raise OpenAIProviderError(
                "OpenAI response did not complete successfully.",
                retryable=False,
                status_code=response.status_code,
            )

        output_items = data.get("output")

        if not isinstance(output_items, list):
            raise OpenAIProviderError(
                "OpenAI API returned an invalid output format.",
                retryable=False,
                status_code=response.status_code,
            )

        text_parts = []

        for item in output_items:
            if not isinstance(item, dict):
                raise OpenAIProviderError(
                    "OpenAI API returned malformed output items.",
                    retryable=False,
                    status_code=response.status_code,
                )

            if item.get("type") != "message":
                continue

            content_items = item.get("content")

            if not isinstance(content_items, list):
                raise OpenAIProviderError(
                    "OpenAI API returned malformed message content.",
                    retryable=False,
                    status_code=response.status_code,
                )

            for content in content_items:
                if not isinstance(content, dict):
                    raise OpenAIProviderError(
                        "OpenAI API returned malformed content items.",
                        retryable=False,
                        status_code=response.status_code,
                    )

                if content.get("type") == "output_text":
                    text = content.get("text")

                    if not isinstance(text, str):
                        raise OpenAIProviderError(
                            "OpenAI API returned invalid output text.",
                            retryable=False,
                            status_code=response.status_code,
                        )

                    text_parts.append(text)

        generated_text = "".join(text_parts).strip()

        if not generated_text:
            raise OpenAIProviderError(
                "OpenAI API returned an empty or invalid response.",
                retryable=False,
                status_code=response.status_code,
            )

        usage = data.get("usage")

        if not isinstance(usage, dict):
            raise OpenAIProviderError(
                "OpenAI API returned invalid token usage.",
                retryable=False,
                status_code=response.status_code,
            )

        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")

        if (
            isinstance(input_tokens, bool)
            or not isinstance(input_tokens, int)
            or input_tokens < 0
            or isinstance(output_tokens, bool)
            or not isinstance(output_tokens, int)
            or output_tokens < 0
        ):
            raise OpenAIProviderError(
                "OpenAI API returned invalid token usage.",
                retryable=False,
                status_code=response.status_code,
            )

        response_model = data.get("model", model)

        if not isinstance(response_model, str) or not response_model.strip():
            raise OpenAIProviderError(
                "OpenAI API returned an invalid model identifier.",
                retryable=False,
                status_code=response.status_code,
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
