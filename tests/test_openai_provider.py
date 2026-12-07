
import httpx
import pytest

from backend.inference.providers.base import GenerationResult, ProviderError
from backend.inference.providers.openai_provider import (
    OpenAIProvider,
    OpenAIProviderError,
)


@pytest.fixture
def provider():
    return OpenAIProvider(
        api_key="test-api-key",
        base_url="https://api.openai.com/v1",
    )


def successful_response():
    return {
        "id": "resp_test",
        "model": "gpt-4o-mini",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Artificial intelligence enables machines to perform intelligent tasks.",
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 12,
            "output_tokens": 18,
        },
    }


@pytest.mark.asyncio
async def test_successful_generation(provider, monkeypatch):
    async def mock_post(self, url, **kwargs):
        assert url.endswith("/responses")
        assert kwargs["headers"]["Authorization"] == (
            "Bearer test-api-key"
        )
        assert kwargs["json"]["model"] == "gpt-4o-mini"

        return httpx.Response(
            200,
            json=successful_response(),
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    result = await provider.generate(
        prompt="Explain artificial intelligence.",
        model="gpt-4o-mini",
    )

    assert isinstance(result, GenerationResult)
    assert result.model == "gpt-4o-mini"
    assert "Artificial intelligence" in result.response
    assert result.input_tokens == 12
    assert result.output_tokens == 18
    assert result.total_duration_ms >= 0
    assert result.load_duration_ms == 0.0


@pytest.mark.asyncio
async def test_missing_api_key():
    provider = OpenAIProvider(api_key=None)

    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate(
            prompt="Hello",
            model="gpt-4o-mini",
        )

    assert exc_info.value.retryable is False
    assert "not configured" in str(exc_info.value)


@pytest.mark.asyncio
async def test_empty_prompt_is_rejected(provider):
    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate(
            prompt="   ",
            model="gpt-4o-mini",
        )

    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_empty_model_is_rejected(provider):
    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate(
            prompt="Hello",
            model=" ",
        )

    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_invalid_max_tokens_is_rejected(provider):
    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate(
            prompt="Hello",
            model="gpt-4o-mini",
            max_tokens=0,
        )

    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_invalid_temperature_is_rejected(provider):
    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate(
            prompt="Hello",
            model="gpt-4o-mini",
            temperature=3.0,
        )

    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_connection_error_is_retryable(provider, monkeypatch):
    async def mock_post(self, url, **kwargs):
        raise httpx.ConnectError(
            "connection failed",
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate("Hello", "gpt-4o-mini")

    assert exc_info.value.retryable is True
    assert "Cannot connect" in str(exc_info.value)


@pytest.mark.asyncio
async def test_timeout_error_is_retryable(provider, monkeypatch):
    async def mock_post(self, url, **kwargs):
        raise httpx.ReadTimeout(
            "request timed out",
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate("Hello", "gpt-4o-mini")

    assert exc_info.value.retryable is True
    assert "timed out" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "retryable"),
    [
        (400, False),
        (401, False),
        (404, False),
        (429, True),
        (500, True),
        (503, True),
    ],
)
async def test_http_errors(provider, monkeypatch, status_code, retryable):
    async def mock_post(self, url, **kwargs):
        return httpx.Response(
            status_code,
            json={"error": {"message": "test error"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate("Hello", "gpt-4o-mini")

    assert exc_info.value.retryable is retryable
    assert exc_info.value.status_code == status_code
    assert f"HTTP {status_code}" in str(exc_info.value)


@pytest.mark.asyncio
async def test_invalid_json_is_rejected(provider, monkeypatch):
    async def mock_post(self, url, **kwargs):
        return httpx.Response(
            200,
            text="not-json",
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate("Hello", "gpt-4o-mini")

    assert exc_info.value.retryable is False
    assert "invalid JSON" in str(exc_info.value)


@pytest.mark.asyncio
async def test_incomplete_response_is_rejected(provider, monkeypatch):
    async def mock_post(self, url, **kwargs):
        return httpx.Response(
            200,
            json={
                "status": "incomplete",
                "output": [],
                "usage": {},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    with pytest.raises(OpenAIProviderError):
        await provider.generate("Hello", "gpt-4o-mini")


@pytest.mark.asyncio
async def test_empty_output_is_rejected(provider, monkeypatch):
    async def mock_post(self, url, **kwargs):
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [],
                "usage": {},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate("Hello", "gpt-4o-mini")

    assert "empty or invalid" in str(exc_info.value)


@pytest.mark.asyncio
async def test_invalid_token_usage_is_rejected(provider, monkeypatch):
    data = successful_response()
    data["usage"]["input_tokens"] = -1

    async def mock_post(self, url, **kwargs):
        return httpx.Response(
            200,
            json=data,
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)

    with pytest.raises(OpenAIProviderError) as exc_info:
        await provider.generate("Hello", "gpt-4o-mini")

    assert "invalid token usage" in str(exc_info.value)


def test_openai_error_inherits_shared_provider_error():
    error = OpenAIProviderError(
        "Test error",
        retryable=False,
        status_code=401,
    )

    assert isinstance(error, ProviderError)
    assert error.retryable is False
    assert error.status_code == 401


def test_provider_rejects_non_positive_timeout():
    with pytest.raises(ValueError):
        OpenAIProvider(
            api_key="test-api-key",
            timeout_seconds=0,
        )
