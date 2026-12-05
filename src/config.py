"""Environment configuration used by the YooKassa MCP client."""

from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    yookassa_mcp_url: str = "https://mcp.yookassa.ru/hackathon"
    yookassa_mcp_token: SecretStr = Field(default=SecretStr(""), repr=False)
    mcp_timeout_seconds: float = Field(default=15, gt=0, le=120)
    mcp_read_attempts: int = Field(default=3, ge=1, le=5)

    @field_validator("yookassa_mcp_url")
    @classmethod
    def secure_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Укажите HTTPS URL MCP без учётных данных и параметров.")
        return value


class LLMSettings(BaseSettings):
    """Yandex vision settings; no payment credentials enter this object."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "yandex"
    llm_base_url: str = "https://llm.api.cloud.yandex.net/v1"
    yandex_folder_id: str = Field(default="", repr=False)
    yandex_api_key: SecretStr = Field(default=SecretStr(""), repr=False)
    llm_model: str = ""
    vlm_model: str = ""
    vlm_timeout_seconds: float = Field(default=20, gt=0, le=120)
    vlm_read_attempts: int = Field(default=2, ge=1, le=3)

    @field_validator("llm_base_url")
    @classmethod
    def yandex_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if (
            parts.scheme != "https"
            or parts.hostname not in {"llm.api.cloud.yandex.net", "ai.api.cloud.yandex.net"}
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
            or parts.path.rstrip("/") != "/v1"
            or parts.port not in {None, 443}
        ):
            raise ValueError("Укажите HTTPS /v1 endpoint Yandex AI Studio.")
        return value.rstrip("/")
