
import pytest
from pydantic import ValidationError

from backend.core.config import Settings, get_settings


def test_settings_can_be_created_repeatedly():
    first = Settings(_env_file=None)
    second = Settings(_env_file=None)
    assert first.APP_NAME == second.APP_NAME
    assert first.APP_VERSION == second.APP_VERSION


def test_settings_ignores_unknown_values():
    settings = Settings(UNKNOWN_SETTING="ignored", _env_file=None)
    assert settings.APP_NAME == "NeuroRoute"


def test_settings_config_is_case_sensitive():
    assert Settings.model_config["case_sensitive"] is True


def test_settings_accepts_all_valid_values_together():
    settings = Settings(
        APP_NAME="NeuroRoute Test",
        APP_VERSION="2.0.0",
        APP_ENV="testing",
        DEBUG=True,
        API_HOST="localhost",
        API_PORT=9000,
        DATABASE_URL="sqlite:///./test.db",
        OLLAMA_BASE_URL="http://localhost:11434",
        LOG_LEVEL="DEBUG",
        TOOL_API_KEY="test-secret",
        TRUSTED_PROXY_IPS="127.0.0.1",
        MAX_REQUEST_BODY_SIZE=2048,
        _env_file=None,
    )
    assert settings.APP_NAME == "NeuroRoute Test"
    assert settings.APP_VERSION == "2.0.0"
    assert settings.APP_ENV == "testing"
    assert settings.API_PORT == 9000
    assert settings.MAX_REQUEST_BODY_SIZE == 2048


@pytest.mark.parametrize("environment", ["development", "testing"])
def test_non_production_allows_debug(environment):
    settings = Settings(APP_ENV=environment, DEBUG=True, _env_file=None)
    assert settings.DEBUG is True


def test_production_requires_debug_disabled_even_with_api_key():
    with pytest.raises(ValidationError):
        Settings(
            APP_ENV="production",
            DEBUG=True,
            TOOL_API_KEY="production-secret",
            _env_file=None,
        )


@pytest.mark.parametrize("api_key", ["", "   ", "\t", "\n"])
def test_production_rejects_blank_api_keys(api_key):
    with pytest.raises(ValidationError):
        Settings(
            APP_ENV="production",
            DEBUG=False,
            TOOL_API_KEY=api_key,
            _env_file=None,
        )


def test_production_accepts_configured_api_key():
    settings = Settings(
        APP_ENV="production",
        DEBUG=False,
        TOOL_API_KEY="production-secret",
        _env_file=None,
    )
    assert settings.TOOL_API_KEY == "production-secret"


@pytest.mark.parametrize(
    "proxy_list",
    [
        "127.0.0.1",
        "10.0.0.0/8",
        "192.168.1.0/24,127.0.0.1",
        "2001:db8::1",
        "2001:db8::/32",
    ],
)
def test_trusted_proxy_ips_accepts_ipv4_and_ipv6(proxy_list):
    settings = Settings(TRUSTED_PROXY_IPS=proxy_list, _env_file=None)
    assert settings.TRUSTED_PROXY_IPS == proxy_list


def test_trusted_proxy_ips_accepts_empty_entries():
    settings = Settings(
        TRUSTED_PROXY_IPS="127.0.0.1,,10.0.0.0/8,",
        _env_file=None,
    )
    assert settings.TRUSTED_PROXY_IPS == "127.0.0.1,,10.0.0.0/8,"


@pytest.mark.parametrize(
    "proxy",
    ["256.1.1.1", "192.168.1.1/33", "2001:db8::/129", "not-an-ip"],
)
def test_trusted_proxy_ips_rejects_invalid_networks(proxy):
    with pytest.raises(ValidationError):
        Settings(TRUSTED_PROXY_IPS=proxy, _env_file=None)


@pytest.mark.parametrize("size", [1, 512, 1024, 1024 * 1024])
def test_request_body_size_accepts_positive_sizes(size):
    settings = Settings(MAX_REQUEST_BODY_SIZE=size, _env_file=None)
    assert settings.MAX_REQUEST_BODY_SIZE == size


@pytest.mark.parametrize("port", [1, 65535])
def test_api_port_accepts_boundary_values(port):
    settings = Settings(API_PORT=port, _env_file=None)
    assert settings.API_PORT == port


@pytest.mark.parametrize(
    "level",
    ["debug", "info", "warning", "error", "critical"],
)
def test_log_level_normalizes_all_supported_levels(level):
    settings = Settings(LOG_LEVEL=level, _env_file=None)
    assert settings.LOG_LEVEL == level.upper()


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost",
        "https://localhost",
        "http://127.0.0.1:11434",
        "https://ollama.example.com:443",
    ],
)
def test_ollama_url_accepts_valid_host_and_port_combinations(url):
    settings = Settings(OLLAMA_BASE_URL=url, _env_file=None)
    assert settings.OLLAMA_BASE_URL == url.rstrip("/")


def test_ollama_url_removes_multiple_trailing_slashes():
    settings = Settings(
        OLLAMA_BASE_URL="http://localhost:11434///",
        _env_file=None,
    )
    assert settings.OLLAMA_BASE_URL == "http://localhost:11434"


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/model",
        "javascript://localhost",
        "http://user@localhost",
        "http://:password@localhost",
        "http://localhost:99999",
    ],
)
def test_ollama_url_rejects_unsafe_or_invalid_urls(url):
    with pytest.raises(ValidationError):
        Settings(OLLAMA_BASE_URL=url, _env_file=None)


@pytest.mark.parametrize(
    "value",
    ["  Custom App  ", "NeuroRoute API", "Platform"],
)
def test_app_name_normalizes_valid_values(value):
    settings = Settings(APP_NAME=value, _env_file=None)
    assert settings.APP_NAME == value.strip()


@pytest.mark.parametrize(
    "value",
    ["  1.2.3  ", "2.0.0", "2026.12"],
)
def test_app_version_normalizes_valid_values(value):
    settings = Settings(APP_VERSION=value, _env_file=None)
    assert settings.APP_VERSION == value.strip()


def test_database_url_preserves_valid_connection_string():
    url = "postgresql://user:password@localhost:5432/neuroroute"
    settings = Settings(DATABASE_URL=url, _env_file=None)
    assert settings.DATABASE_URL == url


def test_tool_api_key_preserves_valid_value():
    settings = Settings(
        TOOL_API_KEY="another-test-secret",
        _env_file=None,
    )
    assert settings.TOOL_API_KEY == "another-test-secret"


def test_settings_returns_expected_default_values():
    settings = Settings(_env_file=None)
    assert settings.APP_NAME == "NeuroRoute"
    assert settings.APP_VERSION == "1.0.0"
    assert settings.APP_ENV == "development"
    assert settings.DEBUG is True
    assert settings.API_HOST == "127.0.0.1"
    assert settings.API_PORT == 8000
    assert settings.LOG_LEVEL == "INFO"


def test_get_settings_returns_settings_instance():
    settings = get_settings()
    assert isinstance(settings, Settings)
