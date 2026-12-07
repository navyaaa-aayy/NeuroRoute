
import pytest
from pydantic import ValidationError

from backend.core.config import Settings


def test_max_request_body_size_default():
    settings = Settings(_env_file=None)
    assert settings.MAX_REQUEST_BODY_SIZE == 10 * 1024 * 1024


def test_max_request_body_size_accepts_valid_value():
    settings = Settings(MAX_REQUEST_BODY_SIZE=1024, _env_file=None)
    assert settings.MAX_REQUEST_BODY_SIZE == 1024


@pytest.mark.parametrize("value", [0, -1, -100])
def test_max_request_body_size_rejects_invalid_value(value):
    with pytest.raises(ValidationError):
        Settings(MAX_REQUEST_BODY_SIZE=value, _env_file=None)


def test_trusted_proxy_ips_default():
    settings = Settings(_env_file=None)
    assert settings.TRUSTED_PROXY_IPS == ""


def test_trusted_proxy_ips_accepts_valid_addresses():
    settings = Settings(
        TRUSTED_PROXY_IPS="127.0.0.1,10.0.0.0/8",
        _env_file=None,
    )
    assert settings.TRUSTED_PROXY_IPS == "127.0.0.1,10.0.0.0/8"


@pytest.mark.parametrize(
    "value",
    ["invalid-ip", "999.999.999.999", "10.0.0.0/99"],
)
def test_trusted_proxy_ips_rejects_invalid_addresses(value):
    with pytest.raises(ValidationError):
        Settings(TRUSTED_PROXY_IPS=value, _env_file=None)


def test_tool_api_key_default(monkeypatch):
    monkeypatch.delenv("TOOL_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.TOOL_API_KEY == ""


def test_tool_api_key_accepts_valid_value():
    settings = Settings(TOOL_API_KEY="test-secret", _env_file=None)
    assert settings.TOOL_API_KEY == "test-secret"


def test_tool_api_key_rejects_whitespace_only():
    with pytest.raises(ValidationError):
        Settings(TOOL_API_KEY="   ", _env_file=None)


def test_app_env_default():
    settings = Settings(_env_file=None)
    assert settings.APP_ENV == "development"


@pytest.mark.parametrize("environment", ["development", "testing"])
def test_supported_application_environments_are_accepted(environment):
    settings = Settings(APP_ENV=environment, _env_file=None)
    assert settings.APP_ENV == environment


def test_supported_application_environments_are_accepted_production():
    settings = Settings(
        APP_ENV="production",
        DEBUG=False,
        TOOL_API_KEY="production-secret",
        _env_file=None,
    )
    assert settings.APP_ENV == "production"


@pytest.mark.parametrize("environment", ["staging", "invalid", ""])
def test_unsupported_application_environments_are_rejected(environment):
    with pytest.raises(ValidationError):
        Settings(APP_ENV=environment, _env_file=None)


def test_production_rejects_debug_enabled():
    with pytest.raises(ValidationError, match="DEBUG must be disabled"):
        Settings(
            APP_ENV="production",
            DEBUG=True,
            TOOL_API_KEY="production-secret",
            _env_file=None,
        )


def test_production_accepts_debug_disabled():
    settings = Settings(
        APP_ENV="production",
        DEBUG=False,
        TOOL_API_KEY="production-secret",
        _env_file=None,
    )
    assert settings.DEBUG is False


def test_production_rejects_missing_tool_api_key():
    with pytest.raises(
        ValidationError,
        match="TOOL_API_KEY must be configured in production",
    ):
        Settings(
            APP_ENV="production",
            DEBUG=False,
            TOOL_API_KEY="",
            _env_file=None,
        )


def test_production_rejects_whitespace_tool_api_key():
    with pytest.raises(ValidationError):
        Settings(
            APP_ENV="production",
            DEBUG=False,
            TOOL_API_KEY="   ",
            _env_file=None,
        )


def test_api_host_default():
    settings = Settings(_env_file=None)
    assert settings.API_HOST == "127.0.0.1"


def test_api_host_accepts_valid_value():
    settings = Settings(API_HOST="0.0.0.0", _env_file=None)
    assert settings.API_HOST == "0.0.0.0"


def test_api_host_trims_whitespace():
    settings = Settings(API_HOST="  localhost  ", _env_file=None)
    assert settings.API_HOST == "localhost"


@pytest.mark.parametrize("value", ["", "   "])
def test_api_host_rejects_empty_value(value):
    with pytest.raises(ValidationError):
        Settings(API_HOST=value, _env_file=None)


def test_api_port_default():
    settings = Settings(_env_file=None)
    assert settings.API_PORT == 8000


@pytest.mark.parametrize("port", [1, 80, 443, 8000, 65535])
def test_api_port_accepts_valid_values(port):
    settings = Settings(API_PORT=port, _env_file=None)
    assert settings.API_PORT == port


@pytest.mark.parametrize("port", [0, -1, 65536])
def test_api_port_rejects_invalid_values(port):
    with pytest.raises(ValidationError):
        Settings(API_PORT=port, _env_file=None)


def test_log_level_default():
    settings = Settings(_env_file=None)
    assert settings.LOG_LEVEL == "INFO"


@pytest.mark.parametrize(
    "level",
    ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
)
def test_log_level_accepts_valid_values(level):
    settings = Settings(LOG_LEVEL=level, _env_file=None)
    assert settings.LOG_LEVEL == level


def test_log_level_normalizes_lowercase():
    settings = Settings(LOG_LEVEL="debug", _env_file=None)
    assert settings.LOG_LEVEL == "DEBUG"


def test_log_level_trims_whitespace():
    settings = Settings(LOG_LEVEL="  warning  ", _env_file=None)
    assert settings.LOG_LEVEL == "WARNING"


@pytest.mark.parametrize("level", ["TRACE", "FATAL", "INVALID", ""])
def test_log_level_rejects_invalid_values(level):
    with pytest.raises(ValidationError):
        Settings(LOG_LEVEL=level, _env_file=None)


def test_database_url_default():
    settings = Settings(_env_file=None)
    assert settings.DATABASE_URL == "sqlite:///./neuroroute.db"


@pytest.mark.parametrize(
    "database_url",
    [
        "sqlite:///./test.db",
        "postgresql://user:password@localhost:5432/neuroroute",
    ],
)
def test_database_url_accepts_valid_non_empty_values(database_url):
    settings = Settings(DATABASE_URL=database_url, _env_file=None)
    assert settings.DATABASE_URL == database_url


def test_database_url_trims_whitespace():
    settings = Settings(
        DATABASE_URL="  sqlite:///./test.db  ",
        _env_file=None,
    )
    assert settings.DATABASE_URL == "sqlite:///./test.db"


@pytest.mark.parametrize("database_url", ["", "   "])
def test_database_url_rejects_empty_values(database_url):
    with pytest.raises(ValidationError):
        Settings(DATABASE_URL=database_url, _env_file=None)


def test_ollama_base_url_default():
    settings = Settings(_env_file=None)
    assert settings.OLLAMA_BASE_URL == "http://localhost:11434"


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434",
        "https://ollama.example.com",
        "http://127.0.0.1:11434",
    ],
)
def test_ollama_base_url_accepts_valid_urls(url):
    settings = Settings(OLLAMA_BASE_URL=url, _env_file=None)
    assert settings.OLLAMA_BASE_URL == url


def test_ollama_base_url_removes_trailing_slash():
    settings = Settings(
        OLLAMA_BASE_URL="http://localhost:11434/",
        _env_file=None,
    )
    assert settings.OLLAMA_BASE_URL == "http://localhost:11434"


def test_ollama_base_url_trims_whitespace():
    settings = Settings(
        OLLAMA_BASE_URL="  http://localhost:11434  ",
        _env_file=None,
    )
    assert settings.OLLAMA_BASE_URL == "http://localhost:11434"


@pytest.mark.parametrize(
    "url",
    [
        "ftp://localhost:11434",
        "http://",
        "http://localhost:invalid",
        "http://localhost:0",
        "http://user:password@localhost:11434",
        "",
        "   ",
    ],
)
def test_ollama_base_url_rejects_invalid_urls(url):
    with pytest.raises(ValidationError):
        Settings(OLLAMA_BASE_URL=url, _env_file=None)


def test_app_name_default():
    settings = Settings(_env_file=None)
    assert settings.APP_NAME == "NeuroRoute"


def test_app_name_accepts_valid_value():
    settings = Settings(APP_NAME="My AI Platform", _env_file=None)
    assert settings.APP_NAME == "My AI Platform"


def test_app_name_trims_whitespace():
    settings = Settings(APP_NAME="  NeuroRoute  ", _env_file=None)
    assert settings.APP_NAME == "NeuroRoute"


@pytest.mark.parametrize("value", ["", "   "])
def test_app_name_rejects_empty_value(value):
    with pytest.raises(ValidationError):
        Settings(APP_NAME=value, _env_file=None)


def test_app_version_default():
    settings = Settings(_env_file=None)
    assert settings.APP_VERSION == "1.0.0"


def test_app_version_accepts_valid_value():
    settings = Settings(APP_VERSION="2.1.0", _env_file=None)
    assert settings.APP_VERSION == "2.1.0"


def test_app_version_trims_whitespace():
    settings = Settings(APP_VERSION="  2.0.0  ", _env_file=None)
    assert settings.APP_VERSION == "2.0.0"


@pytest.mark.parametrize("value", ["", "   "])
def test_app_version_rejects_empty_value(value):
    with pytest.raises(ValidationError):
        Settings(APP_VERSION=value, _env_file=None)


# CORS origin validation tests


def test_cors_origins_default():
    settings = Settings(_env_file=None)

    assert settings.CORS_ORIGINS == (
        "http://localhost:3000,http://localhost:5173"
    )


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:3000",
        "https://example.com",
        "https://app.example.com:8443",
        "http://127.0.0.1:8000",
        "https://example.com.",
    ],
)
def test_cors_origins_accept_valid_origins(origin):
    settings = Settings(CORS_ORIGINS=origin, _env_file=None)

    assert settings.CORS_ORIGINS == origin


def test_cors_origins_trims_whitespace():
    settings = Settings(
        CORS_ORIGINS="  http://localhost:3000 , https://example.com  ",
        _env_file=None,
    )

    assert settings.CORS_ORIGINS == (
        "http://localhost:3000,https://example.com"
    )


def test_cors_origins_removes_trailing_slashes():
    settings = Settings(
        CORS_ORIGINS="https://example.com/",
        _env_file=None,
    )

    assert settings.CORS_ORIGINS == "https://example.com"


def test_cors_origins_removes_duplicates():
    settings = Settings(
        CORS_ORIGINS=(
            "http://localhost:3000,"
            "https://example.com,"
            "http://localhost:3000"
        ),
        _env_file=None,
    )

    assert settings.CORS_ORIGINS == (
        "http://localhost:3000,https://example.com"
    )


def test_cors_origins_rejects_empty_value():
    with pytest.raises(ValidationError, match="at least one valid origin"):
        Settings(CORS_ORIGINS=" , ", _env_file=None)


@pytest.mark.parametrize(
    "origin",
    [
        "ftp://example.com",
        "file://example.com",
        "http://",
        "http:///path",
        "http://user:password@example.com",
        "https://example.com/path",
        "https://example.com?query=value",
        "https://example.com#fragment",
        "https://example.com:invalid",
        "https://example.com:0",
        "*",
    ],
)
def test_cors_origins_reject_invalid_origins(origin):
    with pytest.raises(ValidationError):
        Settings(CORS_ORIGINS=origin, _env_file=None)
