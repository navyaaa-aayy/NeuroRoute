
from dataclasses import dataclass

import httpx

from backend.core.config import settings
from backend.inference.providers.base import (
    GenerationResult,
    ProviderError,
)


class OllamaProviderError(ProviderError):
    """Raised when Ollama inference fails."""


@dataclass(frozen=True)
class OllamaGenerationResult(GenerationResult):
    """Ollama-compatible generation result."""

    pass


class OllamaProvider:
    """Asynchronous provider for Ollama's generate API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = 120.0,
    ):
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        resolved_base_url = (
            base_url if base_url is not None else settings.OLLAMA_BASE_URL
        )

        if not isinstance(resolved_base_url, str) or not resolved_base_url.strip():
            raise ValueError("Ollama base URL must be a non-empty string.")

        self.base_url = resolved_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def generate(
        self,
        prompt: str,
        model: str = "qwen2.5:1.5b",
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> OllamaGenerationResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model cannot be empty.")

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):
            raise ValueError("temperature must be between 0 and 2.")

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds
            ) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()

        except httpx.ConnectError as exc:
            raise OllamaProviderError(
                f"Cannot connect to Ollama at {self.base_url}.",
                retryable=True,
            ) from exc

        except httpx.TimeoutException as exc:
            raise OllamaProviderError(
                "Ollama request timed out.",
                retryable=True,
            ) from exc

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code

            raise OllamaProviderError(
                f"Ollama returned HTTP {status_code}.",
                retryable=status_code >= 500 or status_code == 429,
                status_code=status_code,
            ) from exc

        except httpx.RequestError as exc:
            raise OllamaProviderError(
                "Ollama request failed.",
                retryable=True,
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaProviderError(
                "Ollama returned invalid JSON.",
                retryable=False,
            ) from exc

        if not isinstance(data, dict):
            raise OllamaProviderError(
                "Ollama returned an invalid response format.",
                retryable=False,
            )

        generated_text = data.get("response")

        if not isinstance(generated_text, str) or not generated_text.strip():
            raise OllamaProviderError(
                "Ollama returned an empty or invalid response.",
                retryable=False,
            )

        def parse_count(value) -> int:
            if isinstance(value, bool):
                return 0

            if isinstance(value, int) and value >= 0:
                return value

            return 0

        def parse_duration(value) -> float:
            if isinstance(value, bool):
                return 0.0

            if isinstance(value, (int, float)) and value >= 0:
                return round(value / 1_000_000, 3)

            return 0.0

        return OllamaGenerationResult(
            model=model,
            response=generated_text,
            input_tokens=parse_count(data.get("prompt_eval_count")),
            output_tokens=parse_count(data.get("eval_count")),
            total_duration_ms=parse_duration(
                data.get("total_duration")
            ),
            load_duration_ms=parse_duration(
                data.get("load_duration")
            ),
        )
