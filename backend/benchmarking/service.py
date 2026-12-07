
import logging
from collections.abc import Sequence
from types import SimpleNamespace

from backend.benchmarking.models import (
    BenchmarkCase,
    BenchmarkResult,
    BenchmarkSummary,
)
from backend.evaluation.metrics import evaluate_answer
from backend.inference.execution_service import (
    InferenceExecutionError,
    InferenceExecutionService,
    UnsupportedRuntimeModelError,
)
from backend.inference.model_registry import (
    ModelProfile,
    ModelRegistry,
)
from backend.inference.runtime_config import RuntimeTarget
from backend.orchestration.cost_estimator import CostEstimator
from backend.schemas.request import QualityLevel


logger = logging.getLogger("neuroroute.benchmarking")


class BenchmarkService:
    """Benchmarks selected models using NeuroRoute's inference pipeline."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        execution_service: InferenceExecutionService,
        cost_estimator: CostEstimator | None = None,
    ):
        if not isinstance(model_registry, ModelRegistry):
            raise TypeError("model_registry must be a ModelRegistry.")

        if not isinstance(
            execution_service,
            InferenceExecutionService,
        ):
            raise TypeError(
                "execution_service must be an InferenceExecutionService."
            )

        if cost_estimator is not None and not isinstance(
            cost_estimator,
            CostEstimator,
        ):
            raise TypeError("cost_estimator must be a CostEstimator.")

        self.model_registry = model_registry
        self.execution_service = execution_service
        self.cost_estimator = cost_estimator or CostEstimator()

    @staticmethod
    def _validate_quality_level(
        quality_level: QualityLevel,
    ) -> None:
        if not isinstance(quality_level, QualityLevel):
            raise ValueError("quality_level must be a QualityLevel.")

    def _resolve_provider(
        self,
        selected_model: str,
        runtime_model: str,
        fallback_used: bool,
        profile: ModelProfile,
    ) -> str:
        """Identify the provider that generated the benchmark answer."""

        primary_target = self.execution_service.runtime_map.get(
            selected_model
        )

        if primary_target is None:
            legacy_model = self.execution_service.model_map.get(
                selected_model
            )
            if legacy_model is not None:
                primary_target = RuntimeTarget(
                    provider="ollama",
                    model=legacy_model,
                )

        if primary_target is not None:
            if (
                not fallback_used
                and primary_target.model == runtime_model
            ):
                return primary_target.provider

            for fallback in self.execution_service.fallback_model_map.get(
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

                if target.model == runtime_model:
                    return target.provider

        for candidate in self.model_registry.list_models():
            target = self.execution_service.runtime_map.get(
                candidate.model_id
            )

            if target is not None and target.model == runtime_model:
                return target.provider

        return profile.provider

    def _estimate_cost(
        self,
        profile: ModelProfile,
        prompt: str,
        output_tokens: int,
    ) -> float:
        estimate = self.cost_estimator.estimate(
            model=profile,
            prompt=prompt,
            expected_output_tokens=output_tokens,
        )
        return estimate.total_estimated_cost_usd

    async def benchmark_model(
        self,
        case: BenchmarkCase,
        model_id: str,
        quality_level: QualityLevel = QualityLevel.BALANCED,
    ) -> BenchmarkResult:
        """Run one benchmark case against one selected model."""

        if not isinstance(case, BenchmarkCase):
            raise TypeError("case must be a BenchmarkCase.")

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        self._validate_quality_level(quality_level)

        profile = self.model_registry.get(model_id)

        if profile is None:
            raise ValueError(f"Unknown benchmark model: {model_id}")

        if not profile.is_available:
            return self._build_failure_result(
                case=case,
                profile=profile,
                error="Model is not available.",
            )

        try:
            decision = SimpleNamespace(
                selected_model=profile.model_id,
            )

            execution = await self.execution_service.execute(
                decision=decision,
                prompt=case.prompt,
                quality_level=quality_level,
            )

            provider = self._resolve_provider(
                selected_model=model_id,
                runtime_model=execution.runtime_model,
                fallback_used=execution.fallback_used,
                profile=profile,
            )

            if execution.execution_duration_ms > 0:
                tokens_per_second = (
                    execution.output_tokens
                    / (execution.execution_duration_ms / 1000)
                )
            else:
                tokens_per_second = 0.0

            estimated_cost = self._estimate_cost(
                profile=profile,
                prompt=case.prompt,
                output_tokens=execution.output_tokens,
            )

            quality_score = None

            if case.expected_answer is not None:
                scores = evaluate_answer(
                    actual=execution.answer,
                    expected=case.expected_answer,
                )
                quality_score = scores["relevance_score"]

            result = BenchmarkResult(
                case_id=case.case_id,
                model_id=model_id,
                provider=provider,
                success=True,
                execution_duration_ms=execution.execution_duration_ms,
                input_tokens=execution.input_tokens,
                output_tokens=execution.output_tokens,
                tokens_per_second=tokens_per_second,
                estimated_cost_usd=estimated_cost,
                quality_score=quality_score,
            )

            logger.info(
                "benchmark_model_completed",
                extra={
                    "case_id": case.case_id,
                    "model_id": model_id,
                    "provider": provider,
                    "execution_duration_ms": (
                        execution.execution_duration_ms
                    ),
                    "tokens_per_second": tokens_per_second,
                    "estimated_cost_usd": estimated_cost,
                    "quality_score": quality_score,
                    "fallback_used": execution.fallback_used,
                },
            )

            return result

        except (
            UnsupportedRuntimeModelError,
            InferenceExecutionError,
        ) as exc:
            logger.warning(
                "benchmark_model_failed",
                extra={
                    "case_id": case.case_id,
                    "model_id": model_id,
                    "error_type": type(exc).__name__,
                },
            )

            return self._build_failure_result(
                case=case,
                profile=profile,
                error="Benchmark execution failed.",
            )

        except Exception as exc:
            logger.exception(
                "benchmark_model_unexpected_failure",
                extra={
                    "case_id": case.case_id,
                    "model_id": model_id,
                    "error_type": type(exc).__name__,
                },
            )

            return self._build_failure_result(
                case=case,
                profile=profile,
                error="Unexpected benchmark execution failure.",
            )

    @staticmethod
    def _build_failure_result(
        case: BenchmarkCase,
        profile: ModelProfile,
        error: str,
    ) -> BenchmarkResult:
        return BenchmarkResult(
            case_id=case.case_id,
            model_id=profile.model_id,
            provider=profile.provider,
            success=False,
            execution_duration_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            tokens_per_second=0.0,
            estimated_cost_usd=0.0,
            quality_score=None,
            error=error,
        )

    async def benchmark_cases(
        self,
        cases: Sequence[BenchmarkCase],
        model_ids: Sequence[str] | None = None,
        quality_level: QualityLevel = QualityLevel.BALANCED,
    ) -> BenchmarkSummary:
        """Benchmark multiple cases against selected models."""

        if isinstance(cases, (str, bytes)):
            raise TypeError(
                "cases must be a sequence of BenchmarkCase objects."
            )

        case_items = tuple(cases)

        if not all(
            isinstance(case, BenchmarkCase)
            for case in case_items
        ):
            raise TypeError("Every item must be a BenchmarkCase.")

        self._validate_quality_level(quality_level)

        if model_ids is None:
            selected_model_ids = tuple(
                profile.model_id
                for profile in self.model_registry.get_available_models()
            )
        else:
            if isinstance(model_ids, (str, bytes)):
                raise TypeError(
                    "model_ids must be a sequence of model IDs."
                )

            selected_model_ids = tuple(model_ids)

        if not selected_model_ids:
            raise ValueError(
                "At least one benchmark model must be selected."
            )

        if not all(
            isinstance(model_id, str) and model_id.strip()
            for model_id in selected_model_ids
        ):
            raise ValueError(
                "Every model ID must be a non-empty string."
            )

        if len(set(selected_model_ids)) != len(selected_model_ids):
            raise ValueError("Duplicate model IDs are not allowed.")

        for model_id in selected_model_ids:
            if self.model_registry.get(model_id) is None:
                raise ValueError(
                    f"Unknown benchmark model: {model_id}"
                )

        results = []

        for model_id in selected_model_ids:
            for case in case_items:
                result = await self.benchmark_model(
                    case=case,
                    model_id=model_id,
                    quality_level=quality_level,
                )
                results.append(result)

        summary = self.summarize_results(results)

        logger.info(
            "benchmark_run_completed",
            extra={
                "total_cases": summary.total_cases,
                "successful_cases": summary.successful_cases,
                "failed_cases": summary.failed_cases,
                "average_latency_ms": summary.average_latency_ms,
                "total_tokens_per_second": (
                    summary.total_tokens_per_second
                ),
                "total_estimated_cost_usd": (
                    summary.total_estimated_cost_usd
                ),
                "average_quality_score": (
                    summary.average_quality_score
                ),
            },
        )

        return summary

    @staticmethod
    def summarize_results(
        results: Sequence[BenchmarkResult],
    ) -> BenchmarkSummary:
        """Aggregate benchmark results into a summary."""

        if isinstance(results, (str, bytes)):
            raise TypeError(
                "results must be a sequence of BenchmarkResult objects."
            )

        result_items = tuple(results)

        if not all(
            isinstance(result, BenchmarkResult)
            for result in result_items
        ):
            raise TypeError(
                "Every item must be a BenchmarkResult."
            )

        total_cases = len(result_items)

        successful_results = tuple(
            result for result in result_items if result.success
        )

        successful_cases = len(successful_results)
        failed_cases = total_cases - successful_cases

        if total_cases:
            average_latency = sum(
                result.execution_duration_ms
                for result in result_items
            ) / total_cases
        else:
            average_latency = 0.0

        total_output_tokens = sum(
            result.output_tokens for result in successful_results
        )

        total_execution_seconds = sum(
            result.execution_duration_ms
            for result in successful_results
        ) / 1000

        if total_execution_seconds > 0:
            total_tokens_per_second = (
                total_output_tokens / total_execution_seconds
            )
        else:
            total_tokens_per_second = 0.0

        total_cost = sum(
            result.estimated_cost_usd
            for result in result_items
        )

        quality_scores = [
            result.quality_score
            for result in successful_results
            if result.quality_score is not None
        ]

        average_quality = (
            sum(quality_scores) / len(quality_scores)
            if quality_scores
            else None
        )

        return BenchmarkSummary(
            total_cases=total_cases,
            successful_cases=successful_cases,
            failed_cases=failed_cases,
            average_latency_ms=average_latency,
            total_tokens_per_second=total_tokens_per_second,
            total_estimated_cost_usd=total_cost,
            average_quality_score=average_quality,
            results=result_items,
        )
