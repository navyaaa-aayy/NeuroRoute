
"""
Shared runtime configuration for NeuroRoute.

Defines logical-to-runtime model mappings and provider assignments.
"""

from dataclasses import dataclass

from backend.core.config import settings


@dataclass(frozen=True)
class RuntimeTarget:
    """Identifies the provider and runtime model for inference."""

    provider: str
    model: str


DEFAULT_MODEL_MAP = {
    "balanced-local": "qwen2.5:1.5b",
}


DEFAULT_RUNTIME_MAP = {
    "balanced-local": RuntimeTarget(
        provider="ollama",
        model="qwen2.5:1.5b",
    ),
    "advanced-openai": RuntimeTarget(
        provider="openai",
        model="gpt-4o-mini",
    ),
    "advanced-anthropic": RuntimeTarget(
        provider="anthropic",
        model="claude-3-5-haiku-latest",
    ),
}


def get_available_model_ids() -> frozenset[str]:
    """Return model IDs whose providers are configured."""

    available = {"balanced-local"}

    if settings.OPENAI_API_KEY is not None:
        available.add("advanced-openai")

    if settings.ANTHROPIC_API_KEY is not None:
        available.add("advanced-anthropic")

    return frozenset(available)


def get_runtime_model(logical_model_id: str) -> str | None:
    """Resolve a logical model ID to its runtime model."""

    target = DEFAULT_RUNTIME_MAP.get(logical_model_id)
    return target.model if target else None


def get_runtime_target(
    logical_model_id: str,
) -> RuntimeTarget | None:
    """Resolve a logical model ID to its provider and runtime."""

    return DEFAULT_RUNTIME_MAP.get(logical_model_id)
