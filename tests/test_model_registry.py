
import pytest

from backend.inference.default_models import create_default_registry
from backend.inference.model_registry import (
    ModelCapability,
    ModelProfile,
    ModelRegistry,
)


def test_default_registry_contains_four_models():
    registry = create_default_registry()

    assert registry.count() == 4


def test_get_model():
    registry = create_default_registry()

    model = registry.get("balanced-local")

    assert model is not None
    assert model.model_id == "balanced-local"
    assert model.provider == "ollama"


def test_find_models_by_capability():
    registry = create_default_registry()

    models = registry.find_by_capability(
        ModelCapability.CODING
    )

    # Only balanced-local currently has an available runtime.
    assert len(models) == 1
    assert models[0].model_id == "balanced-local"
    assert models[0].is_available is True


def test_unknown_model_returns_none():
    registry = create_default_registry()

    model = registry.get("unknown-model")

    assert model is None


def test_duplicate_model_registration_fails():
    registry = create_default_registry()

    existing_model = registry.get("balanced-local")

    with pytest.raises(ValueError):
        registry.register(existing_model)


def test_invalid_quality_score_fails():
    registry = ModelRegistry()

    invalid_model = ModelProfile(
        model_id="invalid-model",
        provider="test",
        display_name="Invalid Model",
        capabilities=frozenset({
            ModelCapability.GENERAL,
        }),
        input_cost_per_1k_tokens=0.0,
        output_cost_per_1k_tokens=0.0,
        estimated_latency_ms=1000,
        max_context_tokens=4096,
        quality_score=1.5,
    )

    with pytest.raises(ValueError):
        registry.register(invalid_model)
