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
