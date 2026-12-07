
from backend.core.config import settings
from backend.inference.model_registry import (
    ModelCapability,
    ModelProfile,
    ModelRegistry,
)
from backend.inference.runtime_config import (
    get_available_model_ids,
)


def create_default_registry() -> ModelRegistry:
    registry = ModelRegistry()

    available_model_ids = get_available_model_ids()

    common_capabilities = frozenset({
        ModelCapability.GENERAL,
        ModelCapability.REASONING,
        ModelCapability.CODING,
        ModelCapability.KNOWLEDGE,
        ModelCapability.SUMMARIZATION,
    })

    registry.register(
        ModelProfile(
            model_id="economy-local",
            provider="ollama",
            display_name="Economy Local Model",
            capabilities=frozenset({
                ModelCapability.GENERAL,
                ModelCapability.SUMMARIZATION,
            }),
            input_cost_per_1k_tokens=0.0,
            output_cost_per_1k_tokens=0.0,
            estimated_latency_ms=1200,
            max_context_tokens=4096,
            quality_score=0.65,
            is_available="economy-local" in available_model_ids,
        )
    )

    registry.register(
        ModelProfile(
            model_id="balanced-local",
            provider="ollama",
            display_name="Balanced Local Model",
            capabilities=common_capabilities,
            input_cost_per_1k_tokens=0.0,
            output_cost_per_1k_tokens=0.0,
            estimated_latency_ms=2500,
            max_context_tokens=8192,
            quality_score=0.80,
            is_available="balanced-local" in available_model_ids,
        )
    )

    registry.register(
        ModelProfile(
            model_id="advanced-openai",
            provider="openai",
            display_name="OpenAI Cloud Model",
            capabilities=common_capabilities,
            input_cost_per_1k_tokens=0.002,
            output_cost_per_1k_tokens=0.006,
            estimated_latency_ms=1800,
            max_context_tokens=128000,
            quality_score=0.95,
            is_available=(
                settings.OPENAI_API_KEY is not None
                and "advanced-openai" in available_model_ids
            ),
        )
    )

    registry.register(
        ModelProfile(
            model_id="advanced-anthropic",
            provider="anthropic",
            display_name="Anthropic Cloud Model",
            capabilities=common_capabilities,
            input_cost_per_1k_tokens=0.003,
            output_cost_per_1k_tokens=0.015,
            estimated_latency_ms=1800,
            max_context_tokens=200000,
            quality_score=0.95,
            is_available=(
                settings.ANTHROPIC_API_KEY is not None
                and "advanced-anthropic" in available_model_ids
            ),
        )
    )

    return registry
