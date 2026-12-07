
import pytest

from backend.inference.providers.base import (
    GenerationResult,
    ProviderError,
)


@pytest.mark.parametrize(
    "message",
    [
        "",
        " ",
        None,
        123,
    ],
)
def test_provider_error_rejects_invalid_message(message):
    with pytest.raises(ValueError, match="message cannot be empty"):
        ProviderError(message)


@pytest.mark.parametrize(
    "retryable",
    [
        0,
        1,
        "true",
        None,
    ],
)
def test_provider_error_rejects_non_boolean_retryable(retryable):
    with pytest.raises(ValueError, match="retryable must be a boolean"):
        ProviderError("Provider failed", retryable=retryable)


@pytest.mark.parametrize(
    "status_code",
    [
        0,
        99,
        600,
        -1,
        200.5,
        True,
        "500",
    ],
)
def test_provider_error_rejects_invalid_status_code(status_code):
    with pytest.raises(ValueError, match="status_code must be an HTTP"):
        ProviderError(
            "Provider failed",
            status_code=status_code,
        )


@pytest.mark.parametrize(
    "status_code",
    [
        None,
        100,
        200,
        404,
        429,
        500,
        599,
    ],
)
def test_provider_error_accepts_valid_status_code(status_code):
    error = ProviderError(
        "Provider failed",
        retryable=False,
        status_code=status_code,
    )

    assert error.retryable is False
    assert error.status_code == status_code


@pytest.mark.parametrize(
    "model",
    [
        "",
        " ",
        None,
        123,
    ],
)
def test_generation_result_rejects_invalid_model(model):
    with pytest.raises(ValueError, match="model cannot be empty"):
        GenerationResult(
            model=model,
            response="Response",
            input_tokens=10,
            output_tokens=20,
            total_duration_ms=15.0,
        )


@pytest.mark.parametrize(
    "response",
    [
        None,
        123,
        [],
        {},
    ],
)
def test_generation_result_rejects_non_string_response(response):
    with pytest.raises(ValueError, match="response must be a string"):
        GenerationResult(
            model="test-model",
            response=response,
            input_tokens=10,
            output_tokens=20,
            total_duration_ms=15.0,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "input_tokens",
        "output_tokens",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        -1,
        -100,
        1.5,
        True,
        "10",
        None,
    ],
)
def test_generation_result_rejects_invalid_token_counts(
    field_name,
    invalid_value,
):
    values = {
        "model": "test-model",
        "response": "Response",
        "input_tokens": 10,
        "output_tokens": 20,
        "total_duration_ms": 15.0,
    }
    values[field_name] = invalid_value

    with pytest.raises(
        ValueError,
        match=f"{field_name} must be a non-negative integer",
    ):
        GenerationResult(**values)


@pytest.mark.parametrize(
    "field_name",
    [
        "total_duration_ms",
        "load_duration_ms",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        -1,
        -0.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "15",
        None,
    ],
)
def test_generation_result_rejects_invalid_durations(
    field_name,
    invalid_value,
):
    values = {
        "model": "test-model",
        "response": "Response",
        "input_tokens": 10,
        "output_tokens": 20,
        "total_duration_ms": 15.0,
        "load_duration_ms": 1.0,
    }
    values[field_name] = invalid_value

    with pytest.raises(
        ValueError,
        match=f"{field_name} must be a finite, non-negative number",
    ):
        GenerationResult(**values)


def test_generation_result_accepts_valid_values():
    result = GenerationResult(
        model="test-model",
        response="Successful response",
        input_tokens=100,
        output_tokens=200,
        total_duration_ms=150.5,
        load_duration_ms=10.5,
    )

    assert result.model == "test-model"
    assert result.response == "Successful response"
    assert result.input_tokens == 100
    assert result.output_tokens == 200
    assert result.total_duration_ms == 150.5
    assert result.load_duration_ms == 10.5


def test_generation_result_accepts_zero_token_counts_and_durations():
    result = GenerationResult(
        model="test-model",
        response="",
        input_tokens=0,
        output_tokens=0,
        total_duration_ms=0,
        load_duration_ms=0,
    )

    assert result.input_tokens == 0
    assert result.output_tokens == 0
    assert result.total_duration_ms == 0
    assert result.load_duration_ms == 0


def test_generation_result_is_immutable():
    result = GenerationResult(
        model="test-model",
        response="Response",
        input_tokens=10,
        output_tokens=20,
        total_duration_ms=15.0,
    )

    with pytest.raises(AttributeError):
        result.response = "Modified response"


def test_generation_result_uses_default_load_duration():
    result = GenerationResult(
        model="test-model",
        response="Successful response",
        input_tokens=10,
        output_tokens=20,
        total_duration_ms=15.0,
    )

    assert result.load_duration_ms == 0.0
