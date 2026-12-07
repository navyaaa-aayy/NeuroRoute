
import math
import threading
from dataclasses import dataclass, field


@dataclass
class InferenceMetrics:
    """Thread-safe aggregate and per-provider inference metrics."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    fallback_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_execution_duration_ms: float = 0.0

    _provider_metrics: dict[str, dict] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )

    _lock: threading.Lock = field(
        default_factory=threading.Lock,
        repr=False,
        compare=False,
    )

    @staticmethod
    def _validate_provider(provider: str | None) -> None:
        if provider is not None and (
            not isinstance(provider, str)
            or not provider.strip()
        ):
            raise ValueError(
                "provider must be a non-empty string or None"
            )

    @staticmethod
    def _validate_success(
        input_tokens: int,
        output_tokens: int,
        execution_duration_ms: float,
        fallback_used: bool,
    ) -> None:
        if (
            not isinstance(input_tokens, int)
            or isinstance(input_tokens, bool)
        ):
            raise TypeError("input_tokens must be an integer")

        if input_tokens < 0:
            raise ValueError("input_tokens cannot be negative")

        if (
            not isinstance(output_tokens, int)
            or isinstance(output_tokens, bool)
        ):
            raise TypeError("output_tokens must be an integer")

        if output_tokens < 0:
            raise ValueError("output_tokens cannot be negative")

        if (
            not isinstance(execution_duration_ms, (int, float))
            or isinstance(execution_duration_ms, bool)
        ):
            raise TypeError(
                "execution_duration_ms must be a number"
            )

        if (
            not math.isfinite(execution_duration_ms)
            or execution_duration_ms < 0
        ):
            raise ValueError(
                "execution_duration_ms must be finite and non-negative"
            )

        if not isinstance(fallback_used, bool):
            raise TypeError("fallback_used must be a boolean")

    @staticmethod
    def _new_provider_metrics() -> dict:
        return {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "fallback_requests": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_execution_duration_ms": 0.0,
        }

    def record_success(
        self,
        input_tokens: int,
        output_tokens: int,
        execution_duration_ms: float,
        fallback_used: bool = False,
        provider: str | None = None,
    ) -> None:
        """Record a successful inference request."""

        self._validate_success(
            input_tokens,
            output_tokens,
            execution_duration_ms,
            fallback_used,
        )
        self._validate_provider(provider)

        with self._lock:
            self.total_requests += 1
            self.successful_requests += 1
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_execution_duration_ms += (
                execution_duration_ms
            )

            if fallback_used:
                self.fallback_requests += 1

            if provider is not None:
                metrics = self._provider_metrics.setdefault(
                    provider,
                    self._new_provider_metrics(),
                )

                metrics["total_requests"] += 1
                metrics["successful_requests"] += 1
                metrics["total_input_tokens"] += input_tokens
                metrics["total_output_tokens"] += output_tokens
                metrics["total_execution_duration_ms"] += (
                    execution_duration_ms
                )

                if fallback_used:
                    metrics["fallback_requests"] += 1

    def record_failure(
        self,
        provider: str | None = None,
    ) -> None:
        """Record a failed inference request."""

        self._validate_provider(provider)

        with self._lock:
            self.total_requests += 1
            self.failed_requests += 1

            if provider is not None:
                metrics = self._provider_metrics.setdefault(
                    provider,
                    self._new_provider_metrics(),
                )

                metrics["total_requests"] += 1
                metrics["failed_requests"] += 1

    @staticmethod
    def _build_provider_snapshot(metrics: dict) -> dict:
        successful = metrics["successful_requests"]
        total = metrics["total_requests"]

        average_latency = (
            metrics["total_execution_duration_ms"] / successful
            if successful
            else 0.0
        )

        success_rate = successful / total if total else 0.0

        return {
            "total_requests": total,
            "successful_requests": successful,
            "failed_requests": metrics["failed_requests"],
            "fallback_requests": metrics["fallback_requests"],
            "total_input_tokens": metrics["total_input_tokens"],
            "total_output_tokens": metrics["total_output_tokens"],
            "average_execution_duration_ms": round(
                average_latency, 3
            ),
            "success_rate": round(success_rate, 4),
        }

    def get_metrics(self) -> dict:
        """Return aggregate and per-provider metric snapshots."""

        with self._lock:
            average_latency = (
                self.total_execution_duration_ms
                / self.successful_requests
                if self.successful_requests
                else 0.0
            )

            success_rate = (
                self.successful_requests / self.total_requests
                if self.total_requests
                else 0.0
            )

            provider_metrics = {
                provider: self._build_provider_snapshot(metrics)
                for provider, metrics in self._provider_metrics.items()
            }

            return {
                "total_requests": self.total_requests,
                "successful_requests": self.successful_requests,
                "failed_requests": self.failed_requests,
                "fallback_requests": self.fallback_requests,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "average_execution_duration_ms": round(
                    average_latency, 3
                ),
                "success_rate": round(success_rate, 4),
                "providers": provider_metrics,
            }

    def reset(self) -> None:
        """Reset all aggregate and provider metrics."""

        with self._lock:
            self.total_requests = 0
            self.successful_requests = 0
            self.failed_requests = 0
            self.fallback_requests = 0
            self.total_input_tokens = 0
            self.total_output_tokens = 0
            self.total_execution_duration_ms = 0.0
            self._provider_metrics.clear()


inference_metrics = InferenceMetrics()
