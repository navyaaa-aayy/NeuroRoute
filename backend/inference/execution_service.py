
import asyncio
import math
import time
from dataclasses import dataclass
from typing import Mapping, Sequence

import structlog

from backend.core.config import settings
from backend.inference.providers.base import (
    GenerationResult,
    InferenceProvider,
    ProviderError,
)
from backend.inference.providers.ollama_provider import OllamaProvider
from backend.inference.providers.openai_provider import OpenAIProvider
from backend.inference.providers.anthropic_provider import (
    AnthropicProvider,
)
from backend.inference.runtime_config import (
    DEFAULT_MODEL_MAP as SHARED_DEFAULT_MODEL_MAP,
    DEFAULT_RUNTIME_MAP,
    RuntimeTarget,
)
from backend.observability.metrics import inference_metrics
from backend.schemas.request import QualityLevel


logger = structlog.get_logger("neuroroute.inference")


class InferenceExecutionError(Exception):
    """Base exception for inference execution failures."""


class UnsupportedRuntimeModelError(InferenceExecutionError):
    """Raised when a selected model has no configured runtime."""


@dataclass(frozen=True)
class InferenceExecutionResult:
    selected_model: str
    runtime_model: str
    answer: str
    input_tokens: int
    output_tokens: int
    total_duration_ms: float
    load_duration_ms: float
    attempts: int
    fallback_used: bool = False
    fallback_model: str | None = None
    execution_duration_ms: float = 0.0


class InferenceExecutionService:
    """Executes inference across providers with retries and fallback."""

    OUTPUT_TOKEN_LIMITS = {
        QualityLevel.ECONOMY: 256,
        QualityLevel.BALANCED: 512,
        QualityLevel.PREMIUM: 1024,
    }

    DEFAULT_MODEL_MAP = SHARED_DEFAULT_MODEL_MAP

    def __init__(
        self,
        provider: InferenceProvider | None = None,
        model_map: Mapping[str, str] | None = None,
        fallback_model_map: Mapping[
            str, Sequence[str | RuntimeTarget]
        ] | None = None,
        max_retries: int = 1,
        retry_delay_seconds: float = 0.5,
        max_retry_delay_seconds: float = 8.0,
        providers: Mapping[str, InferenceProvider] | None = None,
        runtime_map: Mapping[str, RuntimeTarget] | None = None,
    ):
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError(
                "max_retries must be a non-negative integer."
            )

        if (
            not isinstance(retry_delay_seconds, (int, float))
            or not math.isfinite(retry_delay_seconds)
            or retry_delay_seconds < 0
        ):
            raise ValueError(
                "retry_delay_seconds cannot be negative or non-finite."
            )

        if (
            not isinstance(max_retry_delay_seconds, (int, float))
            or not math.isfinite(max_retry_delay_seconds)
            or max_retry_delay_seconds < 0
        ):
            raise ValueError(
                "max_retry_delay_seconds cannot be negative or non-finite."
            )

        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self.max_retry_delay_seconds = max_retry_delay_seconds

        self.model_map = dict(
            model_map
            if model_map is not None
            else self.DEFAULT_MODEL_MAP
        )

        self.runtime_map = dict(
            runtime_map
            if runtime_map is not None
            else DEFAULT_RUNTIME_MAP
        )

        self._runtime_map_explicit = runtime_map is not None
        self._model_map_explicit = model_map is not None

        self.fallback_model_map = {
            key: tuple(models)
            for key, models in (fallback_model_map or {}).items()
        }

        self.provider = provider or OllamaProvider()

        if providers is not None:
            self.providers = dict(providers)
        else:
            self.providers = {
                "ollama": self.provider,
            }

            if settings.OPENAI_API_KEY is not None:
                self.providers["openai"] = OpenAIProvider()

            if settings.ANTHROPIC_API_KEY is not None:
                self.providers["anthropic"] = AnthropicProvider()

        if provider is not None:
            self.providers["ollama"] = provider

    def _get_retry_delay(self, attempt: int) -> float:
        """Calculate capped exponential backoff."""

        delay = self.retry_delay_seconds * (2 ** (attempt - 1))
        return min(delay, self.max_retry_delay_seconds)

    @staticmethod
    def _get_elapsed_ms(started_at: float) -> float:
        """Return elapsed wall-clock time in milliseconds."""

        return round((time.perf_counter() - started_at) * 1000, 3)

    def _resolve_runtime_target(
        self,
        logical_model_id: str,
        legacy_provider: bool = False,
    ) -> RuntimeTarget | None:
        """Resolve a logical model ID to its provider and runtime model."""

        if (
            self._runtime_map_explicit
            and logical_model_id in self.runtime_map
        ):
            return self.runtime_map[logical_model_id]

        if (
            self._model_map_explicit
            and logical_model_id in self.model_map
        ):
            return RuntimeTarget(
                provider="ollama",
                model=self.model_map[logical_model_id],
            )

        if logical_model_id in self.runtime_map:
            return self.runtime_map[logical_model_id]

        runtime_model = self.model_map.get(logical_model_id)

        if runtime_model is None:
            return None

        return RuntimeTarget(
            provider="ollama",
            model=runtime_model,
        )

    def _get_provider(
        self,
        target: RuntimeTarget,
    ) -> InferenceProvider:
        """Return the provider configured for a runtime target."""

        provider = self.providers.get(target.provider)

        if provider is None:
            raise UnsupportedRuntimeModelError(
                f"Provider '{target.provider}' is not configured "
                f"for runtime model '{target.model}'."
            )

        return provider

    def _build_result(
        self,
        decision,
        result: GenerationResult,
        attempts: int,
        fallback_used: bool,
        execution_duration_ms: float = 0.0,
    ) -> InferenceExecutionResult:
        return InferenceExecutionResult(
            selected_model=decision.selected_model,
            runtime_model=result.model,
            answer=result.response,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_duration_ms=result.total_duration_ms,
            load_duration_ms=result.load_duration_ms,
            attempts=attempts,
            fallback_used=fallback_used,
            fallback_model=result.model if fallback_used else None,
            execution_duration_ms=execution_duration_ms,
        )

    def _record_success_metrics(
        self,
        result: GenerationResult,
        execution_duration_ms: float,
        fallback_used: bool,
        provider: str,
    ) -> None:
        """Record aggregate and provider-specific success metrics."""

        inference_metrics.record_success(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            execution_duration_ms=execution_duration_ms,
            fallback_used=fallback_used,
            provider=provider,
        )

    async def execute(
        self,
        decision,
        prompt: str,
        quality_level: QualityLevel = QualityLevel.BALANCED,
    ) -> InferenceExecutionResult:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        execution_started_at = time.perf_counter()
        selected_model = decision.selected_model

        primary_target = self._resolve_runtime_target(
            selected_model,
        )

        if primary_target is None:
            logger.error(
                "inference_runtime_unavailable",
                selected_model=selected_model,
            )
            raise UnsupportedRuntimeModelError(
                f"No runtime is configured for selected model: "
                f"{selected_model}"
            )

        primary_provider = self._get_provider(primary_target)

        fallback_targets = []

        for fallback in self.fallback_model_map.get(
            selected_model, ()
        ):
            if isinstance(fallback, RuntimeTarget):
                target = fallback
            elif isinstance(fallback, str) and fallback:
                target = RuntimeTarget(
                    provider=primary_target.provider,
                    model=fallback,
                )
            else:
                continue

            if target != primary_target:
                fallback_targets.append(target)

        max_tokens = self.OUTPUT_TOKEN_LIMITS[quality_level]
        total_attempts = 0
        last_error = None

        logger.info(
            "inference_started",
            selected_model=selected_model,
            runtime_model=primary_target.model,
            provider=primary_target.provider,
            quality_level=quality_level.value,
            max_tokens=max_tokens,
            fallback_configured=bool(fallback_targets),
        )

        for attempt in range(1, self.max_retries + 2):
            total_attempts += 1
            attempt_started_at = time.perf_counter()

            logger.info(
                "inference_attempt_started",
                selected_model=selected_model,
                runtime_model=primary_target.model,
                provider=primary_target.provider,
                attempt=attempt,
                is_fallback=False,
            )

            try:
                result = await primary_provider.generate(
                    prompt=prompt,
                    model=primary_target.model,
                    temperature=0.2,
                    max_tokens=max_tokens,
                )

                execution_duration_ms = self._get_elapsed_ms(
                    execution_started_at
                )
                attempt_duration_ms = self._get_elapsed_ms(
                    attempt_started_at
                )

                self._record_success_metrics(
                    result=result,
                    execution_duration_ms=execution_duration_ms,
                    fallback_used=False,
                    provider=primary_target.provider,
                )

                execution_result = self._build_result(
                    decision=decision,
                    result=result,
                    attempts=total_attempts,
                    fallback_used=False,
                    execution_duration_ms=execution_duration_ms,
                )

                logger.info(
                    "inference_completed",
                    selected_model=selected_model,
                    runtime_model=result.model,
                    provider=primary_target.provider,
                    attempts=total_attempts,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    total_tokens=(
                        result.input_tokens + result.output_tokens
                    ),
                    latency_ms=result.total_duration_ms,
                    load_duration_ms=result.load_duration_ms,
                    attempt_duration_ms=attempt_duration_ms,
                    execution_duration_ms=execution_duration_ms,
                    fallback_used=False,
                )

                return execution_result

            except ProviderError as exc:
                last_error = exc
                attempt_duration_ms = self._get_elapsed_ms(
                    attempt_started_at
                )

                logger.warning(
                    "inference_attempt_failed",
                    selected_model=selected_model,
                    runtime_model=primary_target.model,
                    provider=primary_target.provider,
                    attempt=attempt,
                    attempt_duration_ms=attempt_duration_ms,
                    retryable=exc.retryable,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    is_fallback=False,
                )

                if not exc.retryable:
                    break

                if attempt <= self.max_retries:
                    retry_delay = self._get_retry_delay(attempt)

                    logger.info(
                        "inference_retry_scheduled",
                        selected_model=selected_model,
                        runtime_model=primary_target.model,
                        provider=primary_target.provider,
                        next_attempt=attempt + 1,
                        retry_delay_seconds=retry_delay,
                        execution_elapsed_ms=self._get_elapsed_ms(
                            execution_started_at
                        ),
                    )

                    await asyncio.sleep(retry_delay)

        if fallback_targets:
            logger.warning(
                "inference_fallback_started",
                selected_model=selected_model,
                provider=primary_target.provider,
                fallback_models=[
                    {
                        "provider": target.provider,
                        "model": target.model,
                    }
                    for target in fallback_targets
                ],
                execution_elapsed_ms=self._get_elapsed_ms(
                    execution_started_at
                ),
            )

        for fallback_target in fallback_targets:
            try:
                fallback_provider = self._get_provider(
                    fallback_target
                )
            except UnsupportedRuntimeModelError as exc:
                last_error = exc

                logger.error(
                    "inference_fallback_provider_unavailable",
                    selected_model=selected_model,
                    runtime_model=fallback_target.model,
                    provider=fallback_target.provider,
                    error=str(exc),
                    is_fallback=True,
                )
                continue

            total_attempts += 1
            attempt_started_at = time.perf_counter()

            logger.info(
                "inference_attempt_started",
                selected_model=selected_model,
                runtime_model=fallback_target.model,
                provider=fallback_target.provider,
                attempt=total_attempts,
                is_fallback=True,
            )

            try:
                result = await fallback_provider.generate(
                    prompt=prompt,
                    model=fallback_target.model,
                    temperature=0.2,
                    max_tokens=max_tokens,
                )

                execution_duration_ms = self._get_elapsed_ms(
                    execution_started_at
                )
                attempt_duration_ms = self._get_elapsed_ms(
                    attempt_started_at
                )

                self._record_success_metrics(
                    result=result,
                    execution_duration_ms=execution_duration_ms,
                    fallback_used=True,
                    provider=fallback_target.provider,
                )

                execution_result = self._build_result(
                    decision=decision,
                    result=result,
                    attempts=total_attempts,
                    fallback_used=True,
                    execution_duration_ms=execution_duration_ms,
                )

                logger.info(
                    "inference_completed",
                    selected_model=selected_model,
                    runtime_model=result.model,
                    provider=fallback_target.provider,
                    attempts=total_attempts,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    total_tokens=(
                        result.input_tokens + result.output_tokens
                    ),
                    latency_ms=result.total_duration_ms,
                    load_duration_ms=result.load_duration_ms,
                    attempt_duration_ms=attempt_duration_ms,
                    execution_duration_ms=execution_duration_ms,
                    fallback_used=True,
                    fallback_model=result.model,
                )

                return execution_result

            except ProviderError as exc:
                last_error = exc
                attempt_duration_ms = self._get_elapsed_ms(
                    attempt_started_at
                )

                logger.error(
                    "inference_fallback_attempt_failed",
                    selected_model=selected_model,
                    runtime_model=fallback_target.model,
                    provider=fallback_target.provider,
                    attempt=total_attempts,
                    attempt_duration_ms=attempt_duration_ms,
                    retryable=exc.retryable,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    is_fallback=True,
                )

        execution_duration_ms = self._get_elapsed_ms(
            execution_started_at
        )

        inference_metrics.record_failure(
            provider=primary_target.provider,
        )

        logger.error(
            "inference_failed",
            selected_model=selected_model,
            provider=primary_target.provider,
            attempts=total_attempts,
            fallback_configured=bool(fallback_targets),
            execution_duration_ms=execution_duration_ms,
            error_type=(
                type(last_error).__name__
                if last_error is not None
                else None
            ),
        )

        raise InferenceExecutionError(
            f"Inference failed after {total_attempts} attempt(s) "
            f"for model '{selected_model}'. "
            f"Last error: {last_error}"
        ) from last_error
