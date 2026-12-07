
import httpx
import pytest

from backend.inference.providers.ollama_provider import (
    OllamaProvider,
    OllamaProviderError,
)


class FakeResponse:
    def __init__(self, data=None, error=None):
        self.data = data
        self.error = error

    def raise_for_status(self):
        if self.error:
            raise self.error

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


class FakeAsyncClient:
    def __init__(self, response=None, error=None, **kwargs):
        self.response = response
        self.error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return None

    async def post(self, url, json):
        if self.error:
            raise self.error
        return self.response


@pytest.mark.asyncio
async def test_ollama_generation_success(monkeypatch):
    response_data = {
        "model": "qwen2.5:1.5b",
        "response": "Artificial intelligence enables machines to perform intelligent tasks.",
        "prompt_eval_count": 12,
        "eval_count": 20,
        "total_duration": 2_000_000_000,
        "load_duration": 500_000_000,
    }

    fake_response = FakeResponse(data=response_data)

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(response=fake_response),
    )

    provider = OllamaProvider()

    result = await provider.generate(
        prompt="Explain artificial intelligence.",
    )

    assert result.model == "qwen2.5:1.5b"
    assert "Artificial intelligence" in result.response
    assert result.input_tokens == 12
    assert result.output_tokens == 20
    assert result.total_duration_ms == 2000
    assert result.load_duration_ms == 500


@pytest.mark.asyncio
async def test_empty_prompt_is_rejected():
    provider = OllamaProvider()

    with pytest.raises(ValueError):
        await provider.generate(prompt="   ")


@pytest.mark.asyncio
async def test_empty_model_name_is_rejected():
    provider = OllamaProvider()

    with pytest.raises(ValueError):
        await provider.generate(
            prompt="Explain AI.",
            model=" ",
        )


@pytest.mark.asyncio
async def test_invalid_temperature_is_rejected():
    provider = OllamaProvider()

    with pytest.raises(ValueError):
        await provider.generate(
            prompt="Explain AI.",
            temperature=3,
        )


@pytest.mark.asyncio
async def test_invalid_max_tokens_is_rejected():
    provider = OllamaProvider()

    with pytest.raises(ValueError):
        await provider.generate(
            prompt="Explain AI.",
            max_tokens=0,
        )


@pytest.mark.asyncio
async def test_connection_error_is_handled(monkeypatch):
    error = httpx.ConnectError(
        "Connection refused",
        request=httpx.Request(
            "POST",
            "http://localhost:11434/api/generate",
        ),
    )

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(error=error),
    )

    provider = OllamaProvider()

    with pytest.raises(OllamaProviderError, match="Cannot connect") as exc_info:
        await provider.generate(prompt="Explain AI.")

    assert exc_info.value.retryable is True


@pytest.mark.asyncio
async def test_timeout_error_is_handled(monkeypatch):
    error = httpx.TimeoutException("Request timed out")

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(error=error),
    )

    provider = OllamaProvider()

    with pytest.raises(OllamaProviderError, match="timed out") as exc_info:
        await provider.generate(prompt="Explain AI.")

    assert exc_info.value.retryable is True


@pytest.mark.asyncio
async def test_http_error_is_handled(monkeypatch):
    request = httpx.Request(
        "POST",
        "http://localhost:11434/api/generate",
    )

    response = httpx.Response(
        404,
        request=request,
        text="Model not found",
    )

    error = httpx.HTTPStatusError(
        "Not found",
        request=request,
        response=response,
    )

    fake_response = FakeResponse(error=error)

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(response=fake_response),
    )

    provider = OllamaProvider()

    with pytest.raises(OllamaProviderError, match="HTTP 404") as exc_info:
        await provider.generate(prompt="Explain AI.")

    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_server_error_is_retryable(monkeypatch):
    request = httpx.Request(
        "POST",
        "http://localhost:11434/api/generate",
    )

    response = httpx.Response(
        500,
        request=request,
        text="Internal server error",
    )

    error = httpx.HTTPStatusError(
        "Internal server error",
        request=request,
        response=response,
    )

    fake_response = FakeResponse(error=error)

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(response=fake_response),
    )

    provider = OllamaProvider()

    with pytest.raises(OllamaProviderError, match="HTTP 500") as exc_info:
        await provider.generate(prompt="Explain AI.")

    assert exc_info.value.retryable is True
    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_invalid_json_response_is_handled(monkeypatch):
    fake_response = FakeResponse(
        data=ValueError("Invalid JSON")
    )

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(response=fake_response),
    )

    provider = OllamaProvider()

    with pytest.raises(OllamaProviderError, match="invalid JSON") as exc_info:
        await provider.generate(prompt="Explain AI.")

    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_malformed_response_format_is_rejected(monkeypatch):
    fake_response = FakeResponse(data=["unexpected", "list"])

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(response=fake_response),
    )

    provider = OllamaProvider()

    with pytest.raises(OllamaProviderError, match="invalid response format") as exc_info:
        await provider.generate(prompt="Explain AI.")

    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_empty_model_response_is_rejected(monkeypatch):
    fake_response = FakeResponse(
        data={
            "model": "qwen2.5:1.5b",
            "response": "",
        }
    )

    monkeypatch.setattr(
        "backend.inference.providers.ollama_provider.httpx.AsyncClient",
        lambda **kwargs: FakeAsyncClient(response=fake_response),
    )

    provider = OllamaProvider()

    with pytest.raises(OllamaProviderError, match="empty or invalid") as exc_info:
        await provider.generate(prompt="Explain AI.")

    assert exc_info.value.retryable is False
