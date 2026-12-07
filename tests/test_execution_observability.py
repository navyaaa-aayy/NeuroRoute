import math
from types import SimpleNamespace

import pytest

from backend.inference.execution_service import (
    InferenceExecutionService,
)
from backend.inference.providers.ollama_provider import (
    OllamaGenerationResult,
    OllamaProviderError,
)
from backend.schemas.request import QualityLevel


class ObservabilityFakeProvider:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1

        if not self.outcomes:
            raise AssertionError("No configured provider outcome remains.")

        outcome = self.outcomes.pop(0)

        if isinstance(outcome, Exception):
            raise outcome

        return outcome


def make_decision():
    return SimpleNamespace(selected_model="balanced-local")


def make_result():
    return OllamaGenerationResult(
        model="qwen2.5:1.5b",
        response="AI enables machines to perform intelligent tasks.",
        input_tokens=10,
        output_tokens=15,
        total_duration_ms=1200.0,
        load_duration_ms=50.0,
    )


@pytest.mark.asyncio
async def test_successful_execution_records_duration():
    provider = ObservabilityFakeProvider([make_result()])
    service = InferenceExecutionService(provider=provider)

    result = await service.execute(
        decision=make_decision(),
        prompt="Explain artificial intelligence.",
        quality_level=QualityLevel.BALANCED,
    )

    assert result.execution_duration_ms >= 0
    assert math.isfinite(result.execution_duration_ms)
    assert result.attempts == 1
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_retry_execution_records_total_duration():
    provider = ObservabilityFakeProvider([
        OllamaProviderError(
            "Temporary connection failure",
            retryable=True,
        ),
        make_result(),
    ])

    service = InferenceExecutionService(
        provider=provider,
        max_retries=1,
        retry_delay_seconds=0,
    )

    result = await service.execute(
        decision=make_decision(),
        prompt="Explain artificial intelligence.",
        quality_level=QualityLevel.BALANCED,
    )

    assert result.execution_duration_ms >= 0
    assert math.isfinite(result.execution_duration_ms)
    assert result.attempts == 2
    assert provider.calls == 2