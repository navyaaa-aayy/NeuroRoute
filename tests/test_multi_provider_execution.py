
from types import SimpleNamespace

import pytest

from backend.inference.execution_service import (
    InferenceExecutionError,
    InferenceExecutionService,
    UnsupportedRuntimeModelError,
)
from backend.inference.providers.base import (
    GenerationResult,
    ProviderError,
)
from backend.inference.runtime_config import RuntimeTarget
from backend.observability.metrics import inference_metrics
from backend.schemas.request import QualityLevel


@pytest.fixture(autouse=True)
def reset_inference_metrics():
    inference_metrics.reset()
    yield
    inference_metrics.reset()


class FakeProvider:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        return GenerationResult(
            model=kwargs["model"],
            response=self.response or "Test response",
            input_tokens=10,
            output_tokens=20,
            total_duration_ms=15.0,
            load_duration_ms=1.0,
        )


class SequencedFakeProvider:
    """Returns or raises successive outcomes for each generation call."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)

        if not self.outcomes:
            raise AssertionError("Unexpected additional provider call.")

        outcome = self.outcomes.pop(0)

        if isinstance(outcome, Exception):
            raise outcome

        return GenerationResult(
            model=kwargs["model"],
            response=outcome,
            input_tokens=10,
            output_tokens=20,
            total_duration_ms=15.0,
            load_duration_ms=1.0,
        )


def make_decision(model):
    return SimpleNamespace(selected_model=model)


@pytest.mark.asyncio
async def test_openai_provider_is_selected():
    openai = FakeProvider(response="OpenAI response")

    service = InferenceExecutionService(
        providers={"openai": openai},
        runtime_map={
            "advanced-openai": RuntimeTarget(
                provider="openai",
                model="gpt-test-model",
            )
        },
        max_retries=0,
    )

    result = await service.execute(
        decision=make_decision("advanced-openai"),
        prompt="Explain AI.",
        quality_level=QualityLevel.BALANCED,
    )

    assert result.answer == "OpenAI response"
    assert result.runtime_model == "gpt-test-model"
    assert result.selected_model == "advanced-openai"
    assert result.fallback_used is False
    assert len(openai.calls) == 1
    assert openai.calls[0]["model"] == "gpt-test-model"

    provider_metrics = inference_metrics.get_metrics()["providers"]
    assert provider_metrics["openai"]["total_requests"] == 1
    assert provider_metrics["openai"]["successful_requests"] == 1
    assert provider_metrics["openai"]["failed_requests"] == 0
    assert provider_metrics["openai"]["total_input_tokens"] == 10
    assert provider_metrics["openai"]["total_output_tokens"] == 20


@pytest.mark.asyncio
async def test_anthropic_provider_is_selected():
    anthropic = FakeProvider(response="Anthropic response")

    service = InferenceExecutionService(
        providers={"anthropic": anthropic},
        runtime_map={
            "advanced-anthropic": RuntimeTarget(
                provider="anthropic",
                model="claude-test-model",
            )
        },
        max_retries=0,
    )

    result = await service.execute(
        decision=make_decision("advanced-anthropic"),
        prompt="Explain AI.",
    )

    assert result.answer == "Anthropic response"
    assert result.runtime_model == "claude-test-model"
    assert len(anthropic.calls) == 1

    provider_metrics = inference_metrics.get_metrics()["providers"]
    assert provider_metrics["anthropic"]["total_requests"] == 1
    assert provider_metrics["anthropic"]["successful_requests"] == 1


@pytest.mark.asyncio
async def test_cross_provider_fallback_from_openai_to_ollama():
    openai = FakeProvider(
        error=ProviderError("OpenAI unavailable", retryable=False)
    )
    ollama = FakeProvider(response="Ollama fallback response")

    service = InferenceExecutionService(
        providers={"openai": openai, "ollama": ollama},
        runtime_map={
            "advanced-openai": RuntimeTarget(
                provider="openai",
                model="gpt-test-model",
            )
        },
        fallback_model_map={
            "advanced-openai": [
                RuntimeTarget(provider="ollama", model="qwen-test-model")
            ]
        },
        max_retries=0,
    )

    result = await service.execute(
        decision=make_decision("advanced-openai"),
        prompt="Explain AI.",
    )

    assert result.answer == "Ollama fallback response"
    assert result.runtime_model == "qwen-test-model"
    assert result.fallback_used is True
    assert result.fallback_model == "qwen-test-model"
    assert result.attempts == 2
    assert len(openai.calls) == 1
    assert len(ollama.calls) == 1

    provider_metrics = inference_metrics.get_metrics()["providers"]
    assert "openai" not in provider_metrics
    assert provider_metrics["ollama"]["total_requests"] == 1
    assert provider_metrics["ollama"]["successful_requests"] == 1
    assert provider_metrics["ollama"]["fallback_requests"] == 1
    assert provider_metrics["ollama"]["total_input_tokens"] == 10
    assert provider_metrics["ollama"]["total_output_tokens"] == 20


@pytest.mark.asyncio
async def test_fallback_skips_unconfigured_provider():
    openai = FakeProvider(
        error=ProviderError("OpenAI unavailable", retryable=False)
    )

    service = InferenceExecutionService(
        providers={"openai": openai},
        runtime_map={
            "advanced-openai": RuntimeTarget(
                provider="openai",
                model="gpt-test-model",
            )
        },
        fallback_model_map={
            "advanced-openai": [
                RuntimeTarget(
                    provider="anthropic",
                    model="claude-test-model",
                )
            ]
        },
        max_retries=0,
    )

    with pytest.raises(InferenceExecutionError) as exc_info:
        await service.execute(
            decision=make_decision("advanced-openai"),
            prompt="Explain AI.",
        )

    assert isinstance(
        exc_info.value.__cause__,
        UnsupportedRuntimeModelError,
    )
    assert "Inference failed" in str(exc_info.value)
    assert len(openai.calls) == 1

    provider_metrics = inference_metrics.get_metrics()["providers"]
    assert provider_metrics["openai"]["total_requests"] == 1
    assert provider_metrics["openai"]["failed_requests"] == 1
    assert "anthropic" not in provider_metrics


@pytest.mark.asyncio
async def test_missing_primary_provider_is_rejected():
    service = InferenceExecutionService(
        providers={},
        runtime_map={
            "advanced-openai": RuntimeTarget(
                provider="openai",
                model="gpt-test-model",
            )
        },
        max_retries=0,
    )

    with pytest.raises(UnsupportedRuntimeModelError):
        await service.execute(
            decision=make_decision("advanced-openai"),
            prompt="Explain AI.",
        )

    assert inference_metrics.get_metrics()["providers"] == {}


@pytest.mark.asyncio
async def test_retryable_provider_error_retries_and_recovers():
    openai = SequencedFakeProvider(
        outcomes=[
            ProviderError("Temporary OpenAI failure", retryable=True),
            "Recovered OpenAI response",
        ]
    )

    service = InferenceExecutionService(
        providers={"openai": openai},
        runtime_map={
            "advanced-openai": RuntimeTarget(
                provider="openai",
                model="gpt-test-model",
            )
        },
        max_retries=1,
        retry_delay_seconds=0,
    )

    result = await service.execute(
        decision=make_decision("advanced-openai"),
        prompt="Explain AI.",
    )

    assert result.answer == "Recovered OpenAI response"
    assert result.attempts == 2
    assert result.fallback_used is False
    assert len(openai.calls) == 2

    provider_metrics = inference_metrics.get_metrics()["providers"]
    assert provider_metrics["openai"]["total_requests"] == 1
    assert provider_metrics["openai"]["successful_requests"] == 1
    assert provider_metrics["openai"]["failed_requests"] == 0


@pytest.mark.asyncio
async def test_multiple_fallback_candidates_are_tried_in_order():
    openai = FakeProvider(
        error=ProviderError("OpenAI unavailable", retryable=False)
    )
    anthropic = FakeProvider(
        error=ProviderError("Anthropic unavailable", retryable=False)
    )
    ollama = FakeProvider(response="Ollama final fallback")

    service = InferenceExecutionService(
        providers={
            "openai": openai,
            "anthropic": anthropic,
            "ollama": ollama,
        },
        runtime_map={
            "advanced-openai": RuntimeTarget(
                provider="openai",
                model="gpt-test-model",
            )
        },
        fallback_model_map={
            "advanced-openai": [
                RuntimeTarget(
                    provider="anthropic",
                    model="claude-test-model",
                ),
                RuntimeTarget(
                    provider="ollama",
                    model="qwen-test-model",
                ),
            ]
        },
        max_retries=0,
    )

    result = await service.execute(
        decision=make_decision("advanced-openai"),
        prompt="Explain AI.",
    )

    assert result.answer == "Ollama final fallback"
    assert result.runtime_model == "qwen-test-model"
    assert result.fallback_used is True
    assert result.fallback_model == "qwen-test-model"
    assert result.attempts == 3

    assert len(openai.calls) == 1
    assert len(anthropic.calls) == 1
    assert len(ollama.calls) == 1

    provider_metrics = inference_metrics.get_metrics()["providers"]
    assert provider_metrics["ollama"]["total_requests"] == 1
    assert provider_metrics["ollama"]["successful_requests"] == 1
    assert provider_metrics["ollama"]["fallback_requests"] == 1
    assert "openai" not in provider_metrics
    assert "anthropic" not in provider_metrics


@pytest.mark.asyncio
async def test_execution_fails_after_all_fallback_candidates_fail():
    openai = FakeProvider(
        error=ProviderError("OpenAI unavailable", retryable=False)
    )
    anthropic = FakeProvider(
        error=ProviderError("Anthropic unavailable", retryable=False)
    )
    ollama = FakeProvider(
        error=ProviderError("Ollama unavailable", retryable=False)
    )

    service = InferenceExecutionService(
        providers={
            "openai": openai,
            "anthropic": anthropic,
            "ollama": ollama,
        },
        runtime_map={
            "advanced-openai": RuntimeTarget(
                provider="openai",
                model="gpt-test-model",
            )
        },
        fallback_model_map={
            "advanced-openai": [
                RuntimeTarget(
                    provider="anthropic",
                    model="claude-test-model",
                ),
                RuntimeTarget(
                    provider="ollama",
                    model="qwen-test-model",
                ),
            ]
        },
        max_retries=0,
    )

    with pytest.raises(InferenceExecutionError) as exc_info:
        await service.execute(
            decision=make_decision("advanced-openai"),
            prompt="Explain AI.",
        )

    assert "3 attempt(s)" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ProviderError)

    assert len(openai.calls) == 1
    assert len(anthropic.calls) == 1
    assert len(ollama.calls) == 1

    provider_metrics = inference_metrics.get_metrics()["providers"]
    assert provider_metrics["openai"]["total_requests"] == 1
    assert provider_metrics["openai"]["failed_requests"] == 1
    assert provider_metrics["openai"]["successful_requests"] == 0
    assert "anthropic" not in provider_metrics
    assert "ollama" not in provider_metrics
