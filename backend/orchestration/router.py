
from dataclasses import dataclass

from backend.core.complexity import ComplexityLevel
from backend.inference.model_registry import (
    ModelCapability,
    ModelRegistry,
)
from backend.orchestration.cost_estimator import CostEstimator
from backend.orchestration.routing_exceptions import (
    NoEligibleModelError,
)
from backend.schemas.request import (
    InferenceRequest,
    QualityLevel,
    TaskType,
)


@dataclass(frozen=True)
class RoutingDecision:
    selected_model: str
    provider: str
    strategy: str
    reason: str
    estimated_latency_ms: int
    estimated_cost_usd: float
    estimated_input_tokens: int
    expected_output_tokens: int
    fallback_used: bool
    rejected_models: tuple[str, ...]


class AdaptiveRouter:
    """Constraint-aware model router with fallback diagnostics."""

    QUALITY_THRESHOLDS = {
        QualityLevel.ECONOMY: 0.0,
        QualityLevel.BALANCED: 0.65,
        QualityLevel.PREMIUM: 0.85,
    }

    TASK_CAPABILITIES = {
        TaskType.GENERAL: ModelCapability.GENERAL,
        TaskType.REASONING: ModelCapability.REASONING,
        TaskType.CODING: ModelCapability.CODING,
        TaskType.KNOWLEDGE: ModelCapability.KNOWLEDGE,
        TaskType.SUMMARIZATION: ModelCapability.SUMMARIZATION,
    }

    def __init__(
        self,
        registry: ModelRegistry,
        cost_estimator: CostEstimator | None = None,
    ):
        self.registry = registry
        self.cost_estimator = cost_estimator or CostEstimator()

    def route(
        self,
        request: InferenceRequest,
        complexity: ComplexityLevel,
    ) -> RoutingDecision:

        required_quality = self.QUALITY_THRESHOLDS[
            request.quality_level
        ]

        capability = self.TASK_CAPABILITIES.get(
            request.task_type or TaskType.GENERAL
        )

        eligible_models = []
        rejected_models = []
        rejection_reasons = []

        available_models = self.registry.get_available_models()

        if not available_models:
            raise NoEligibleModelError(
                ["No models are currently available."]
            )

        for model in self.registry.list_models():

            if not model.is_available:
                rejected_models.append(model.model_id)
                rejection_reasons.append(
                    f"{model.model_id}: unavailable"
                )
                continue

            if capability not in model.capabilities:
                rejected_models.append(model.model_id)
                rejection_reasons.append(
                    f"{model.model_id}: missing task capability"
                )
                continue

            if model.quality_score < required_quality:
                rejected_models.append(model.model_id)
                rejection_reasons.append(
                    f"{model.model_id}: insufficient quality"
                )
                continue

            if model.estimated_latency_ms > request.max_latency_ms:
                rejected_models.append(model.model_id)
                rejection_reasons.append(
                    f"{model.model_id}: latency budget exceeded"
                )
                continue

            estimate = self.cost_estimator.estimate(
                model=model,
                prompt=request.prompt,
                quality_level=request.quality_level.value,
            )

            if (
                estimate.total_estimated_cost_usd
                > request.max_cost_usd
            ):
                rejected_models.append(model.model_id)
                rejection_reasons.append(
                    f"{model.model_id}: cost budget exceeded"
                )
                continue

            eligible_models.append((model, estimate))

        if not eligible_models:
            raise NoEligibleModelError(rejection_reasons)

        # Select the best eligible model according to the
        # complexity level and requested quality preference.
        if complexity == ComplexityLevel.HIGH:
            eligible_models.sort(
                key=lambda item: (
                    -item[0].quality_score,
                    item[1].total_estimated_cost_usd,
                    item[0].estimated_latency_ms,
                )
            )

        elif request.quality_level == QualityLevel.ECONOMY:
            eligible_models.sort(
                key=lambda item: (
                    item[1].total_estimated_cost_usd,
                    item[0].estimated_latency_ms,
                    -item[0].quality_score,
                )
            )

        else:
            eligible_models.sort(
                key=lambda item: (
                    item[1].total_estimated_cost_usd,
                    -item[0].quality_score,
                    item[0].estimated_latency_ms,
                )
            )

        selected, estimate = eligible_models[0]

        # The router has no separate preferred-model selection
        # stage yet. Rejected candidates are diagnostics, not
        # proof that a fallback occurred.
        #
        # Actual execution fallback is tracked separately by
        # InferenceExecutionService.
        fallback_used = False

        return RoutingDecision(
            selected_model=selected.model_id,
            provider=selected.provider,
            strategy=f"{complexity.value}_complexity_routing",
            reason=(
                f"Selected {selected.display_name}. "
                f"Required capability: {capability.value}. "
                f"Quality score: {selected.quality_score}. "
                f"Estimated cost: "
                f"${estimate.total_estimated_cost_usd:.8f}."
            ),
            estimated_latency_ms=selected.estimated_latency_ms,
            estimated_cost_usd=estimate.total_estimated_cost_usd,
            estimated_input_tokens=estimate.input_tokens,
            expected_output_tokens=estimate.expected_output_tokens,
            fallback_used=fallback_used,
            rejected_models=tuple(rejected_models),
        )
