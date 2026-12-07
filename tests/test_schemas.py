
import pytest
from pydantic import ValidationError

from backend.schemas.request import (
    InferenceRequest,
    QualityLevel,
    TaskType,
)


def test_valid_inference_request():
    request = InferenceRequest(
        prompt="Explain adaptive AI inference",
        task_type=TaskType.REASONING,
        quality_level=QualityLevel.PREMIUM,
    )

    assert request.prompt == "Explain adaptive AI inference"
    assert request.quality_level == QualityLevel.PREMIUM


def test_empty_prompt_rejected():
    with pytest.raises(ValidationError):
        InferenceRequest(prompt="")


def test_whitespace_prompt_rejected():
    with pytest.raises(ValidationError):
        InferenceRequest(prompt="   ")


def test_latency_limit_validation():
    with pytest.raises(ValidationError):
        InferenceRequest(
            prompt="Test",
            max_latency_ms=50,
        )


def test_default_values():
    request = InferenceRequest(prompt="Hello")

    assert request.quality_level == QualityLevel.BALANCED
    assert request.require_verification is True
