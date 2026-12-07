
import math
from types import SimpleNamespace

import pytest

from backend.inference.execution_service import (
    InferenceExecutionService,
    InferenceExecutionError,
    UnsupportedRuntimeModelError,
)
from backend.inference.runtime_config import RuntimeTarget
from backend.inference.providers.ollama_provider import (
    OllamaGenerationResult,
    OllamaProviderError,
)
from backend.schemas.request import QualityLevel


class FakeOllamaProvider:
    def __init__(self, result=None, error=None):
        self.result = result or OllamaGenerationResult(
            model="qwen2.5:1.5b",
            response="Artificial intelligence enables machines to perform tasks.",
            input_tokens=12,
            output_tokens=20,
            total_duration_ms=1500.0,
            load_duration_ms=100.0,
        )
        self.error = error
        self.last_arguments = None

    async def generate(self, **kwargs):
        self.last_arguments = kwargs

        if self.error:
            raise self.error

        return self.result


class SequenceFakeOllamaProvider:
    """Returns or raises outcomes in the configured order."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models_called = []

    async def generate(self, **kwargs):
        self.calls += 1
        self.models_called.append(kwargs["model"])

        if not self.outcomes:
            raise AssertionError("No more configured outcomes.")

        outcome = self.outcomes.pop(0)

        if isinstance(outcome, Exception):
            raise outcome

        return outcome


def make_decision(model="balanced-local"):
    return SimpleNamespace(selected_model=model)


def make_generation_result(
    model="qwen2.5:1.5b",
    response="AI enables machines to perform intelligent tasks.",
):
    return OllamaGenerationResult(
        model=model,
        response=response,
        input_tokens=10,
        output_tokens=15,
        total_duration_ms=1200.0,
        load_duration_ms=50.0,
    )


@pytest.mark.asyncio
async def test_execution_service_success():
    provider = FakeOllamaProvider()
    service = InferenceExecutionService(provider=provider)

    result = await service.execute(
        decision=make_decision(),
        prompt="Explain artificial intelligence.",
        quality_level=QualityLevel.BALANCED,
    )

    assert result.selected_model == "balanced-local"
    assert result.runtime_model == "qwen2.5:1.5b"
    assert "Artificial intelligence" in result.answer
    assert result.input_tokens == 12
    assert result.output_tokens == 20
    assert result.total_duration_ms == 1500.0
    assert result.load_duration_ms == 100.0
    assert result.attempts == 1
    assert result.fallback_used is False
    assert result.fallback_model is None


@pytest.mark.asyncio
async def test_execution_service_uses_correct_token_limit():
    provider = FakeOllamaProvider()
    service = InferenceExecutionService(provider=provider)

    await service.execute(
        decision=make_decision(),
        prompt="Explain AI.",
        quality_level=QualityLevel.PREMIUM,
    )

    assert provider.last_arguments["max_tokens"] == 1024


@pytest.mark.asyncio
async def test_execution_service_rejects_unsupported_model():
    service = InferenceExecutionService(
        provider=FakeOllamaProvider()
    )

    with pytest.raises(UnsupportedRuntimeModelError):
        await service.execute(
            decision=make_decision("advanced-cloud"),
            prompt="Explain AI.",
        )


@pytest.mark.asyncio
async def test_execution_service_rejects_empty_prompt():
    service = InferenceExecutionService(
        provider=FakeOllamaProvider()
    )

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        await service.execute(
            decision=make_decision(),
            prompt="   ",
        )


@pytest.mark.asyncio
async def test_execution_service_handles_provider_failure():
    provider = FakeOllamaProvider(
        error=OllamaProviderError("Ollama is unavailable")
    )
    service = InferenceExecutionService(
        provider=provider,
        max_retries=0,
    )

    with pytest.raises(
        InferenceExecutionError,
        match="failed after 1 attempt",
    ):
        await service.execute(
            decision=make_decision(),
            prompt="Explain AI.",
        )


@pytest.mark.asyncio
async def test_execution_retries_and_succeeds_on_second_attempt():
    successful_result = make_generation_result()

    provider = SequenceFakeOllamaProvider([
        OllamaProviderError(
            "Temporary connection failure",
            retryable=True,
        ),
        successful_result,
    ])

    service = InferenceExecutionService(
        provider=provider,
        max_retries=1,
        retry_delay_seconds=0,
    )

    result = await service.execute(
        decision=make_decision(),
        prompt="Explain AI.",
    )

    assert result.answer == successful_result.response
    assert result.attempts == 2
    assert provider.calls == 2
    assert result.fallback_used is False


@pytest.mark.asyncio
async def test_execution_fails_after_all_retry_attempts():
    provider = SequenceFakeOllamaProvider([
        OllamaProviderError("First failure", retryable=True),
        OllamaProviderError("Second failure", retryable=True),
    ])

    service = InferenceExecutionService(
        provider=provider,
        max_retries=1,
        retry_delay_seconds=0,
    )

    with pytest.raises(
        InferenceExecutionError,
        match="failed after 2 attempt",
    ):
        await service.execute(
            decision=make_decision(),
            prompt="Explain AI.",
        )

    assert provider.calls == 2


@pytest.mark.asyncio
async def test_permanent_failure_stops_without_retry():
    provider = SequenceFakeOllamaProvider([
        OllamaProviderError(
            "Model not found",
            retryable=False,
            status_code=404,
        ),
        make_generation_result(
            response="This result should never be reached."
        ),
    ])

    service = InferenceExecutionService(
        provider=provider,
        max_retries=3,
        retry_delay_seconds=0,
    )

    with pytest.raises(
        InferenceExecutionError,
        match="failed after 1 attempt",
    ):
        await service.execute(
            decision=make_decision(),
            prompt="Explain AI.",
        )

    assert provider.calls == 1


def test_exponential_backoff_doubles_delay():
    service = InferenceExecutionService(
        retry_delay_seconds=0.5,
        max_retry_delay_seconds=8.0,
    )

    assert service._get_retry_delay(1) == 0.5
    assert service._get_retry_delay(2) == 1.0
    assert service._get_retry_delay(3) == 2.0
    assert service._get_retry_delay(4) == 4.0
    assert service._get_retry_delay(5) == 8.0


def test_exponential_backoff_respects_maximum_delay():
    service = InferenceExecutionService(
        retry_delay_seconds=0.5,
        max_retry_delay_seconds=3.0,
    )

    assert service._get_retry_delay(1) == 0.5
    assert service._get_retry_delay(2) == 1.0
    assert service._get_retry_delay(3) == 2.0
    assert service._get_retry_delay(4) == 3.0
    assert service._get_retry_delay(5) == 3.0


def test_exponential_backoff_supports_zero_initial_delay():
    service = InferenceExecutionService(
        retry_delay_seconds=0,
        max_retry_delay_seconds=8.0,
    )

    assert service._get_retry_delay(1) == 0
    assert service._get_retry_delay(2) == 0
    assert service._get_retry_delay(3) == 0


def test_execution_service_rejects_negative_max_retry_delay():
    with pytest.raises(
        ValueError,
        match="max_retry_delay_seconds cannot be negative",
    ):
        InferenceExecutionService(
            max_retry_delay_seconds=-1,
        )


# Execution fallback tests


@pytest.mark.asyncio
async def test_execution_uses_fallback_after_primary_failure():
    fallback_result = make_generation_result(
        model="fallback-model",
        response="Answer generated by the fallback model.",
    )

    provider = SequenceFakeOllamaProvider([
        OllamaProviderError(
            "Primary model unavailable",
            retryable=False,
        ),
        fallback_result,
    ])

    service = InferenceExecutionService(
        provider=provider,
        fallback_model_map={
            "balanced-local": ["fallback-model"],
        },
        max_retries=1,
        retry_delay_seconds=0,
    )

    result = await service.execute(
        decision=make_decision(),
        prompt="Explain AI.",
    )

    assert result.answer == fallback_result.response
    assert result.selected_model == "balanced-local"
    assert result.runtime_model == "fallback-model"
    assert result.fallback_used is True
    assert result.fallback_model == "fallback-model"
    assert result.attempts == 2
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_execution_retries_primary_before_using_fallback():
    fallback_result = make_generation_result(
        model="fallback-model",
    )

    provider = SequenceFakeOllamaProvider([
        OllamaProviderError(
            "Temporary primary failure",
            retryable=True,
        ),
        OllamaProviderError(
            "Primary still unavailable",
            retryable=True,
        ),
        fallback_result,
    ])

    service = InferenceExecutionService(
        provider=provider,
        fallback_model_map={
            "balanced-local": ["fallback-model"],
        },
        max_retries=1,
        retry_delay_seconds=0,
    )

    result = await service.execute(
        decision=make_decision(),
        prompt="Explain AI.",
    )

    assert result.fallback_used is True
    assert result.runtime_model == "fallback-model"
    assert result.attempts == 3
    assert provider.models_called == [
        "qwen2.5:1.5b",
        "qwen2.5:1.5b",
        "fallback-model",
    ]


@pytest.mark.asyncio
async def test_execution_counts_all_fallback_attempts():
    fallback_result = make_generation_result(
        model="second-fallback",
    )

    provider = SequenceFakeOllamaProvider([
        OllamaProviderError("Primary failed", retryable=False),
        OllamaProviderError("First fallback failed", retryable=False),
        fallback_result,
    ])

    service = InferenceExecutionService(
        provider=provider,
        fallback_model_map={
            "balanced-local": [
                "first-fallback",
                "second-fallback",
            ],
        },
        max_retries=0,
    )

    result = await service.execute(
        decision=make_decision(),
        prompt="Explain AI.",
    )

    assert result.fallback_used is True
    assert result.fallback_model == "second-fallback"
    assert result.runtime_model == "second-fallback"
    assert result.attempts == 3
    assert provider.calls == 3


@pytest.mark.asyncio
async def test_execution_fails_when_all_fallback_models_fail():
    provider = SequenceFakeOllamaProvider([
        OllamaProviderError("Primary failed", retryable=False),
        OllamaProviderError("Fallback one failed", retryable=False),
        OllamaProviderError("Fallback two failed", retryable=False),
    ])

    service = InferenceExecutionService(
        provider=provider,
        fallback_model_map={
            "balanced-local": [
                "fallback-one",
                "fallback-two",
            ],
        },
        max_retries=0,
    )

    with pytest.raises(
        InferenceExecutionError,
        match="failed after 3 attempt",
    ):
        await service.execute(
            decision=make_decision(),
            prompt="Explain AI.",
        )

    assert provider.calls == 3


@pytest.mark.asyncio
async def test_execution_without_fallback_keeps_original_failure():
    provider = SequenceFakeOllamaProvider([
        OllamaProviderError(
            "Primary model unavailable",
            retryable=False,
        ),
    ])

    service = InferenceExecutionService(
        provider=provider,
        fallback_model_map={},
        max_retries=0,
    )

    with pytest.raises(
        InferenceExecutionError,
        match="failed after 1 attempt",
    ):
        await service.execute(
            decision=make_decision(),
            prompt="Explain AI.",
        )

    assert provider.calls == 1


# Constructor validation tests


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("max_retries", -1),
        ("retry_delay_seconds", -0.1),
        ("max_retry_delay_seconds", -0.1),
    ],
)
def test_execution_service_rejects_negative_configuration(
    parameter,
    value,
):
    with pytest.raises(ValueError):
        InferenceExecutionService(**{parameter: value})


@pytest.mark.parametrize(
    "parameter",
    [
        "retry_delay_seconds",
        "max_retry_delay_seconds",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_execution_service_rejects_non_finite_retry_delays(
    parameter,
    value,
):
    with pytest.raises(ValueError):
        InferenceExecutionService(**{parameter: value})


# Runtime mapping precedence tests


@pytest.mark.asyncio
async def test_custom_model_map_overrides_default_runtime_map():
    provider = FakeOllamaProvider(
        result=make_generation_result(
            model="custom-ollama-model"
        )
    )

    service = InferenceExecutionService(
        provider=provider,
        model_map={
            "balanced-local": "custom-ollama-model",
        },
    )

    await service.execute(
        decision=make_decision("balanced-local"),
        prompt="Explain AI.",
    )

    assert provider.last_arguments["model"] == "custom-ollama-model"


@pytest.mark.asyncio
async def test_custom_model_map_resolves_unknown_logical_model_to_ollama():
    provider = FakeOllamaProvider(
        result=make_generation_result(
            model="custom-ollama-model"
        )
    )

    service = InferenceExecutionService(
        provider=provider,
        model_map={
            "my-custom-model": "custom-ollama-model",
        },
    )

    await service.execute(
        decision=make_decision("my-custom-model"),
        prompt="Explain AI.",
    )

    assert provider.last_arguments["model"] == "custom-ollama-model"


@pytest.mark.asyncio
async def test_explicit_runtime_map_takes_precedence_over_model_map():
    provider = FakeOllamaProvider(
        result=make_generation_result(
            model="explicit-runtime-model"
        )
    )

    service = InferenceExecutionService(
        provider=provider,
        model_map={
            "balanced-local": "custom-ollama-model",
        },
        runtime_map={
            "balanced-local": RuntimeTarget(
                provider="ollama",
                model="explicit-runtime-model",
            ),
        },
    )

    await service.execute(
        decision=make_decision("balanced-local"),
        prompt="Explain AI.",
    )

    assert provider.last_arguments["model"] == "explicit-runtime-model"
