
import pytest
from fastapi import Request

from backend.api.routes.tools import get_client_identifier
from backend.core.config import settings


def create_request(client_ip, forwarded_for=None):
    headers = []

    if forwarded_for is not None:
        headers.append(
            (
                b"x-forwarded-for",
                forwarded_for.encode("utf-8"),
            )
        )

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/v1/tools/execute",
        "raw_path": b"/api/v1/tools/execute",
        "query_string": b"",
        "headers": headers,
        "client": (client_ip, 12345),
        "server": ("testserver", 80),
    }

    return Request(scope)


@pytest.fixture(autouse=True)
def clear_trusted_proxies(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "")


def test_direct_client_address_is_used():
    request = create_request("192.0.2.10", "198.51.100.20")
    assert get_client_identifier(request) == "192.0.2.10"


def test_untrusted_proxy_forwarded_header_is_ignored():
    request = create_request("192.0.2.10", "198.51.100.20")
    assert get_client_identifier(request) == "192.0.2.10"


def test_trusted_proxy_uses_forwarded_client_address(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.1")
    request = create_request("10.0.0.1", "198.51.100.20")
    assert get_client_identifier(request) == "198.51.100.20"


def test_trusted_proxy_chain_selects_first_untrusted_address(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.0/24")
    request = create_request("10.0.0.2", "198.51.100.20, 10.0.0.3")
    assert get_client_identifier(request) == "198.51.100.20"


def test_invalid_forwarded_address_falls_back_to_proxy(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.1")
    request = create_request("10.0.0.1", "not-an-ip-address")
    assert get_client_identifier(request) == "10.0.0.1"


def test_missing_forwarded_header_uses_proxy_address(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.1")
    request = create_request("10.0.0.1")
    assert get_client_identifier(request) == "10.0.0.1"


def test_invalid_trusted_proxy_configuration_is_ignored(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "invalid-proxy-entry")
    request = create_request("10.0.0.1", "198.51.100.20")
    assert get_client_identifier(request) == "10.0.0.1"


def test_ipv6_client_address_is_supported():
    request = create_request("2001:db8::10")
    assert get_client_identifier(request) == "2001:db8::10"


def test_empty_forwarded_header_uses_proxy_address(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.1")
    request = create_request("10.0.0.1", "")
    assert get_client_identifier(request) == "10.0.0.1"


def test_chain_containing_only_trusted_proxies_uses_first_address(
    monkeypatch,
):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.0/24")
    request = create_request("10.0.0.1", "10.0.0.2, 10.0.0.3")
    assert get_client_identifier(request) == "10.0.0.2"


def test_trusted_proxy_chain_supports_ipv6(monkeypatch):
    monkeypatch.setattr(
        settings,
        "TRUSTED_PROXY_IPS",
        "2001:db8:ffff::/48",
    )
    request = create_request(
        "2001:db8:ffff::1",
        "2001:db8::10, 2001:db8:ffff::2",
    )
    assert get_client_identifier(request) == "2001:db8::10"
