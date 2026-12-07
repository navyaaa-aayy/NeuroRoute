
from dataclasses import dataclass, field
from enum import Enum


class ModelCapability(str, Enum):
    GENERAL = "general"
    REASONING = "reasoning"
    CODING = "coding"
    KNOWLEDGE = "knowledge"
    SUMMARIZATION = "summarization"


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    provider: str
    display_name: str

    capabilities: frozenset[ModelCapability]

    input_cost_per_1k_tokens: float
    output_cost_per_1k_tokens: float

    estimated_latency_ms: int
    max_context_tokens: int

    quality_score: float
    is_available: bool = True

    metadata: dict = field(default_factory=dict)


class ModelRegistry:
    """
    Central registry for available inference models.

    Stores model capabilities and operational characteristics.
    """

    def __init__(self):
        self._models: dict[str, ModelProfile] = {}

    def register(self, profile: ModelProfile) -> None:
        if profile.model_id in self._models:
            raise ValueError(
                f"Model already registered: {profile.model_id}"
            )

        if profile.input_cost_per_1k_tokens < 0:
            raise ValueError("Input cost cannot be negative")

        if profile.output_cost_per_1k_tokens < 0:
            raise ValueError("Output cost cannot be negative")

        if profile.estimated_latency_ms <= 0:
            raise ValueError("Latency must be positive")

        if profile.max_context_tokens <= 0:
            raise ValueError("Context window must be positive")

        if not 0 <= profile.quality_score <= 1:
            raise ValueError("Quality score must be between 0 and 1")

        self._models[profile.model_id] = profile

    def get(self, model_id: str) -> ModelProfile | None:
        return self._models.get(model_id)

    def list_models(self) -> list[ModelProfile]:
        return list(self._models.values())

    def get_available_models(self) -> list[ModelProfile]:
        return [
            model
            for model in self._models.values()
            if model.is_available
        ]

    def find_by_capability(
        self,
        capability: ModelCapability,
    ) -> list[ModelProfile]:
        return [
            model
            for model in self.get_available_models()
            if capability in model.capabilities
        ]

    def remove(self, model_id: str) -> bool:
        return self._models.pop(model_id, None) is not None

    def count(self) -> int:
        return len(self._models)
