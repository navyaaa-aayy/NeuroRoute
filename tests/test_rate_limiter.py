
import pytest

from backend.core.rate_limiter import RateLimiter


def test_allows_requests_within_limit():
    limiter = RateLimiter(max_requests=3, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is True


def test_rejects_requests_after_limit():
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is False


def test_clients_have_independent_limits():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-2") is True
    assert limiter.is_allowed("client-1") is False


def test_remaining_requests():
    limiter = RateLimiter(max_requests=3, window_seconds=60)

    assert limiter.remaining_requests("client-1") == 3

    limiter.is_allowed("client-1")

    assert limiter.remaining_requests("client-1") == 2


def test_reset_single_client():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    limiter.is_allowed("client-1")
    limiter.reset("client-1")

    assert limiter.is_allowed("client-1") is True


def test_reset_all_clients():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    limiter.is_allowed("client-1")
    limiter.is_allowed("client-2")

    limiter.reset()

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-2") is True


def test_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        RateLimiter(max_requests=0)

    with pytest.raises(ValueError):
        RateLimiter(window_seconds=0)


def test_rejects_empty_client_id():
    limiter = RateLimiter()

    with pytest.raises(ValueError):
        limiter.is_allowed("")

    with pytest.raises(ValueError):
        limiter.remaining_requests("")


def test_expired_requests_are_removed(monkeypatch):
    import backend.core.rate_limiter as rate_limiter_module

    current_time = [100.0]
    monkeypatch.setattr(
        rate_limiter_module.time,
        "monotonic",
        lambda: current_time[0],
    )

    limiter = RateLimiter(max_requests=1, window_seconds=10)

    assert limiter.is_allowed("client-1") is True
    assert limiter.is_allowed("client-1") is False

    current_time[0] = 111.0

    assert limiter.is_allowed("client-1") is True
