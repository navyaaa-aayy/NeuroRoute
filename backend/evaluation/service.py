
import logging
import math
from collections.abc import Sequence

from backend.core.complexity import ComplexityEstimator
from backend.evaluation.metrics import evaluate_answer
from backend.evaluation.models import (
    EvaluationCase,
    EvaluationResult,
    EvaluationSummary,
)
from backend.inference.execution_service import (
    InferenceExecutionError,
    InferenceExecutionService,
    UnsupportedRuntimeModelError,
)
from backend.orchestration.router import AdaptiveRouter
from backend.orchestration.routing_exceptions import NoEligibleModelError
from backend.schemas.request import (
    InferenceRequest,
    QualityLevel,
    TaskType,
)


logger = logging.getLogger("neuroroute.evaluation")


class EvaluationService:
    """Evaluates model answers using NeuroRoute's inference pipeline."""

    def __init__(
        self,
        complexity_estimator: ComplexityEstimator,
        adaptive_router: AdaptiveRouter,
        execution_service: InferenceExecutionService,
        quality_level: QualityLevel = QualityLevel.BALANCED,
        max_latency_ms: int = 10000,
        max_cost_usd: float = 0.05,
        relevance_threshold: float = 0.5,
    ):
        if not isinstance(complexity_estimator, ComplexityEstimator):
            raise TypeError(
                "complexity_estimator must be a ComplexityEstimator."
            )

        if not isinstance(adaptive_router, AdaptiveRouter):
            raise TypeError(
                "adaptive_router must be an AdaptiveRouter."
            )

        if not isinstance(
            execution_service,
            InferenceExecutionService,
        ):
            raise TypeError(
                "execution_service must be an InferenceExecutionService."
            )

        if not isinstance(quality_level, QualityLevel):
            raise ValueError("quality_level must be a QualityLevel.")

        if (
            isinstance(max_latency_ms, bool)
            or not isinstance(max_latency_ms, int)
            or not 100 <= max_latency_ms <= 120000
        ):
            raise ValueError(
                "max_latency_ms must be an integer between 100 and 120000."
            )

        if (
            isinstance(max_cost_usd, bool)
            or not isinstance(max_cost_usd, (int, float))
            or not math.isfinite(max_cost_usd)
            or not 0 < max_cost_usd <= 10
        ):
            raise ValueError(
                "max_cost_usd must be greater than 0 and at most 10."
            )

        if (
            isinstance(relevance_threshold, bool)
            or not isinstance(relevance_threshold, (int, float))
            or not math.isfinite(relevance_threshold)
            or not 0 <= relevance_threshold <= 1
        ):
            raise ValueError(
                "relevance_threshold must be between 0 and 1."
            )

        self.complexity_estimator = complexity_estimator
        self.adaptive_router = adaptive_router
        self.execution_service = execution_service
        self.quality_level = quality_level
        self.max_latency_ms = max_latency_ms
        self.max_cost_usd = float(max_cost_usd)
        self.relevance_threshold = float(relevance_threshold)

    async def evaluate_case(
        self,
        case: EvaluationCase,
        task_type: TaskType | None = None,
        quality_level: QualityLevel | None = None,
        max_latency_ms: int | None = None,
        max_cost_usd: float | None = None,
        relevance_threshold: float | None = None,
    ) -> EvaluationResult:
        """Run one evaluation case through the normal inference pipeline."""

        if not isinstance(case, EvaluationCase):
            raise TypeError("case must be an EvaluationCase.")

        selected_quality = (
            self.quality_level
            if quality_level is None
            else quality_level
        )
        selected_latency = (
            self.max_latency_ms
            if max_latency_ms is None
            else max_latency_ms
        )
        selected_cost = (
            self.max_cost_usd
            if max_cost_usd is None
            else max_cost_usd
        )
        selected_threshold = (
            self.relevance_threshold
            if relevance_threshold is None
            else relevance_threshold
        )

        if not isinstance(selected_quality, QualityLevel):
            raise ValueError("quality_level must be a QualityLevel.")

        if (
            isinstance(selected_latency, bool)
            or not isinstance(selected_latency, int)
            or not 100 <= selected_latency <= 120000
        ):
            raise ValueError(
                "max_latency_ms must be an integer between 100 and 120000."
            )

        if (
            isinstance(selected_cost, bool)
            or not isinstance(selected_cost, (int, float))
            or not math.isfinite(selected_cost)
            or not 0 < selected_cost <= 10
        ):
            raise ValueError(
                "max_cost_usd must be greater than 0 and at most 10."
            )

        if (
            isinstance(selected_threshold, bool)
            or not isinstance(selected_threshold, (int, float))
            or not math.isfinite(selected_threshold)
            or not 0 <= selected_threshold <= 1
        ):
            raise ValueError(
                "relevance_threshold must be between 0 and 1."
            )

        request = InferenceRequest(
            prompt=case.prompt,
            task_type=task_type,
            quality_level=selected_quality,
            max_latency_ms=selected_latency,
            max_cost_usd=float(selected_cost),
            use_retrieval=False,
        )

        complexity = self.complexity_estimator.estimate(
            prompt=request.prompt,
            task_type=(
                request.task_type.value
                if request.task_type
                else None
            ),
        )

        try:
            decision = self.adaptive_router.route(
                request=request,
                complexity=complexity.level,
            )

        except NoEligibleModelError as exc:
            logger.warning(
                "evaluation_routing_failed",
                extra={
                    "case_id": case.case_id,
                    "error_type": type(exc).__name__,
                },
            )

            return self._build_failure_result(
                case=case,
                error=exc,
            )

        try:
            execution = await self.execution_service.execute(
                decision=decision,
                prompt=request.prompt,
                quality_level=request.quality_level,
            )

        except (
            UnsupportedRuntimeModelError,
            InferenceExecutionError,
        ) as exc:
            logger.warning(
                "evaluation_execution_failed",
                extra={
                    "case_id": case.case_id,
                    "selected_model": decision.selected_model,
                    "provider": decision.provider,
                    "error_type": type(exc).__name__,
                },
            )

            return self._build_failure_result(
                case=case,
                error=exc,
                provider=decision.provider,
            )

        scores = evaluate_answer(
            actual=execution.answer,
            expected=case.expected_answer,
            minimum_relevance=selected_threshold,
        )

        result = EvaluationResult(
            case_id=case.case_id,
            actual_answer=execution.answer,
            relevance_score=scores["relevance_score"],
            exact_match=scores["exact_match"],
            passed=scores["passed"],
            execution_duration_ms=execution.execution_duration_ms,
            provider=decision.provider,
        )

        logger.info(
            "evaluation_case_completed",
            extra={
                "case_id": case.case_id,
                "provider": decision.provider,
                "relevance_score": result.relevance_score,
                "exact_match": result.exact_match,
                "passed": result.passed,
                "execution_duration_ms": (
                    result.execution_duration_ms
                ),
            },
        )

        return result

    @staticmethod
    def _build_failure_result(
        case: EvaluationCase,
        error: Exception,
        provider: str | None = None,
    ) -> EvaluationResult:
        """Convert an inference failure into an evaluation result."""

        return EvaluationResult(
            case_id=case.case_id,
            actual_answer="",
            relevance_score=0.0,
            exact_match=False,
            passed=False,
            execution_duration_ms=0.0,
            provider=provider,
            error=f"{type(error).__name__}: {error}",
        )

    @staticmethod
    def summarize_results(
        results: Sequence[EvaluationResult],
    ) -> EvaluationSummary:
        """Aggregate individual evaluation results into a summary."""

        if isinstance(results, (str, bytes)):
            raise TypeError(
                "results must be a sequence of EvaluationResult objects."
            )

        result_items = tuple(results)

        if not all(
            isinstance(result, EvaluationResult)
            for result in result_items
        ):
            raise TypeError(
                "Every item must be an EvaluationResult."
            )

        total_cases = len(result_items)
        passed_cases = sum(
            1 for result in result_items if result.passed
        )
        failed_cases = total_cases - passed_cases

        if total_cases:
            average_relevance = sum(
                result.relevance_score
                for result in result_items
            ) / total_cases

            exact_match_rate = sum(
                1 for result in result_items if result.exact_match
            ) / total_cases

            average_duration = sum(
                result.execution_duration_ms
                for result in result_items
            ) / total_cases
        else:
            average_relevance = 0.0
            exact_match_rate = 0.0
            average_duration = 0.0

        return EvaluationSummary(
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            average_relevance_score=average_relevance,
            exact_match_rate=exact_match_rate,
            average_execution_duration_ms=average_duration,
            results=result_items,
        )

    async def evaluate_cases(
        self,
        cases: Sequence[EvaluationCase],
        task_type: TaskType | None = None,
        quality_level: QualityLevel | None = None,
        max_latency_ms: int | None = None,
        max_cost_usd: float | None = None,
        relevance_threshold: float | None = None,
    ) -> EvaluationSummary:
        """Evaluate a collection of cases sequentially."""

        if isinstance(cases, (str, bytes)):
            raise TypeError(
                "cases must be a sequence of EvaluationCase objects."
            )

        case_items = tuple(cases)

        if not all(
            isinstance(case, EvaluationCase)
            for case in case_items
        ):
            raise TypeError(
                "Every item must be an EvaluationCase."
            )

        results = []

        for case in case_items:
            result = await self.evaluate_case(
                case=case,
                task_type=task_type,
                quality_level=quality_level,
                max_latency_ms=max_latency_ms,
                max_cost_usd=max_cost_usd,
                relevance_threshold=relevance_threshold,
            )
            results.append(result)

        summary = self.summarize_results(results)

        logger.info(
            "evaluation_run_completed",
            extra={
                "total_cases": summary.total_cases,
                "passed_cases": summary.passed_cases,
                "failed_cases": summary.failed_cases,
                "average_relevance_score": (
                    summary.average_relevance_score
                ),
                "exact_match_rate": summary.exact_match_rate,
            },
        )

        return summary
