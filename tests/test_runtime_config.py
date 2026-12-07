
from backend.inference.runtime_config import (
    DEFAULT_MODEL_MAP,
    get_available_model_ids,
    get_runtime_model,
)


def test_default_model_map_contains_balanced_local():
    assert DEFAULT_MODEL_MAP["balanced-local"] == "qwen2.5:1.5b"


def test_get_available_model_ids_returns_configured_models():
    assert get_available_model_ids() == frozenset({
        "balanced-local",
    })


def test_get_runtime_model_returns_configured_runtime():
    assert get_runtime_model("balanced-local") == "qwen2.5:1.5b"


def test_get_runtime_model_returns_none_for_unknown_model():
    assert get_runtime_model("unknown-model") is None
