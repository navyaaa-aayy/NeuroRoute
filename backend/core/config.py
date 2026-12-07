
import ipaddress
from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "NeuroRoute"
    APP_VERSION: str = "1.0.0"
    APP_ENV: Literal["development", "testing", "production"] = "development"
    DEBUG: bool = True

    API_HOST: str = "127.0.0.1"
    API_PORT: int = Field(default=8000, ge=1, le=65535)

    CORS_ORIGINS: str = (
        "http://localhost:3000,http://localhost:5173"
    )

    DATABASE_URL: str = "sqlite:///./neuroroute.db"
    QDRANT_STORAGE_PATH: str = "./qdrant_storage"

    # Local inference provider.
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # OpenAI provider.
    OPENAI_API_KEY: SecretStr | None = Field(
        default=None,
        repr=False,
    )
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"

    # Anthropic provider.
    ANTHROPIC_API_KEY: SecretStr | None = Field(
        default=None,
        repr=False,
    )
    ANTHROPIC_BASE_URL: str = "https://api.anthropic.com"

    LOG_LEVEL: str = "INFO"

    TOOL_API_KEY: str = ""

    TRUSTED_PROXY_IPS: str = ""

    MAX_REQUEST_BODY_SIZE: int = Field(
        default=10 * 1024 * 1024,
        gt=0,
        description="Maximum allowed HTTP request body size in bytes.",
    )

    @field_validator(
        "APP_NAME",
        "APP_VERSION",
        "API_HOST",
        "DATABASE_URL",
        "QDRANT_STORAGE_PATH",
        "OLLAMA_BASE_URL",
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
    )
    @classmethod
    def validate_non_empty_strings(cls, value: str, info) -> str:
        if not value.strip():
            raise ValueError(
                f"{info.field_name} cannot be empty or whitespace."
            )

        return value.strip()

    @field_validator("CORS_ORIGINS")
    @classmethod
    def validate_cors_origins(cls, value: str) -> str:
        origins = [
            origin.strip().rstrip("/")
            for origin in value.split(",")
            if origin.strip()
        ]

        if not origins:
            raise ValueError(
                "CORS_ORIGINS must contain at least one valid origin."
            )

        validated_origins = []

        for origin in origins:
            parsed_url = urlsplit(origin)

            if parsed_url.scheme not in {"http", "https"}:
                raise ValueError(
                    f"Invalid CORS origin: {origin}. "
                    "Origins must use HTTP or HTTPS."
                )

            if not parsed_url.hostname:
                raise ValueError(
                    f"Invalid CORS origin: {origin}. "
                    "A hostname is required."
                )

            if parsed_url.username or parsed_url.password:
                raise ValueError(
                    f"Invalid CORS origin: {origin}. "
                    "Credentials are not allowed."
                )

            if parsed_url.path or parsed_url.query or parsed_url.fragment:
                raise ValueError(
                    f"Invalid CORS origin: {origin}. "
                    "Origins must not contain paths, queries, or fragments."
                )

            try:
                port = parsed_url.port
            except ValueError as exc:
                raise ValueError(
                    f"Invalid port in CORS origin: {origin}."
                ) from exc

            if port == 0:
                raise ValueError(
                    f"Port in CORS origin must be between 1 and 65535: "
                    f"{origin}."
                )

            validated_origins.append(origin)

        return ",".join(dict.fromkeys(validated_origins))

    @field_validator(
        "OLLAMA_BASE_URL",
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
    )
    @classmethod
    def validate_provider_base_urls(cls, value: str, info) -> str:
        parsed_url = urlsplit(value)

        if parsed_url.scheme not in {"http", "https"}:
            raise ValueError(
                f"{info.field_name} must use HTTP or HTTPS."
            )

        if not parsed_url.hostname:
            raise ValueError(
                f"{info.field_name} must contain a valid hostname."
            )

        if parsed_url.username or parsed_url.password:
            raise ValueError(
                f"{info.field_name} must not contain embedded credentials."
            )

        try:
            port = parsed_url.port
        except ValueError as exc:
            raise ValueError(
                f"{info.field_name} contains an invalid port."
            ) from exc

        if port == 0:
            raise ValueError(
                f"{info.field_name} port must be between 1 and 65535."
            )

        return value.rstrip("/")

    @field_validator("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    @classmethod
    def validate_cloud_api_keys(
        cls,
        value: SecretStr | None,
    ) -> SecretStr | None:
        if value is None:
            return None

        if not value.get_secret_value().strip():
            return None

        return value

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized_value = value.strip().upper()

        valid_levels = {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        }

        if normalized_value not in valid_levels:
            raise ValueError(
                f"Invalid LOG_LEVEL: {value}. "
                f"Choose one of: {', '.join(sorted(valid_levels))}."
            )

        return normalized_value

    @field_validator("TOOL_API_KEY")
    @classmethod
    def validate_tool_api_key(cls, value: str) -> str:
        if value and not value.strip():
            raise ValueError(
                "TOOL_API_KEY cannot contain only whitespace."
            )

        return value

    @field_validator("TRUSTED_PROXY_IPS")
    @classmethod
    def validate_trusted_proxy_ips(cls, value: str) -> str:
        for proxy in value.split(","):
            proxy = proxy.strip()

            if not proxy:
                continue

            try:
                ipaddress.ip_network(proxy, strict=False)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid trusted proxy IP or network: {proxy}"
                ) from exc

        return value

    @model_validator(mode="after")
    def validate_production_settings(self):
        if self.APP_ENV == "production":
            if self.DEBUG:
                raise ValueError(
                    "DEBUG must be disabled in production."
                )

            if not self.TOOL_API_KEY.strip():
                raise ValueError(
                    "TOOL_API_KEY must be configured in production."
                )

        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
