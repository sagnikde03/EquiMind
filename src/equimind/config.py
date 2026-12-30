"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["gemini", "openai", "anthropic", "openai_compatible"]
RoutingMode = Literal["conditioned", "unconditioned"]


class Settings(BaseSettings):
    """Typed runtime settings for the EquiMind service and CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Application
    env: Literal["development", "staging", "production", "test"] = Field(
        default="development", alias="EQUIMIND_ENV"
    )
    host: str = Field(default="0.0.0.0", alias="EQUIMIND_HOST")
    port: int = Field(default=8000, alias="EQUIMIND_PORT", ge=1, le=65535)
    log_level: str = Field(default="INFO", alias="EQUIMIND_LOG_LEVEL")
    log_json: bool = Field(default=False, alias="EQUIMIND_LOG_JSON")
    cors_origins_raw: str = Field(
        default="",
        alias="EQUIMIND_CORS_ORIGINS",
    )

    # Security
    api_key: SecretStr | None = Field(default=None, alias="EQUIMIND_API_KEY")

    # Database
    database_url: str = Field(
        default="sqlite:///./data/equimind.db",
        alias="EQUIMIND_DATABASE_URL",
    )

    # Input Agent / Model Registry
    model_dir: Path = Field(default=Path("./artifacts/models"), alias="EQUIMIND_MODEL_DIR")
    active_model_id: str | None = Field(default=None, alias="EQUIMIND_ACTIVE_MODEL_ID")
    uncertainty_threshold: float = Field(
        default=0.55, alias="EQUIMIND_UNCERTAINTY_THRESHOLD", ge=0.0, le=1.0
    )

    # LLM Configuration
    llm_provider: LLMProviderName = Field(default="gemini", alias="EQUIMIND_LLM_PROVIDER")
    llm_model: str = Field(default="gemini-3.5-flash-lite", alias="EQUIMIND_LLM_MODEL")
    judge_model: str | None = Field(default=None, alias="EQUIMIND_JUDGE_MODEL")
    output_model: str | None = Field(default=None, alias="EQUIMIND_OUTPUT_MODEL")
    llm_timeout_seconds: float = Field(
        default=45.0, alias="EQUIMIND_LLM_TIMEOUT_SECONDS", gt=1.0, le=300.0
    )
    llm_max_retries: int = Field(default=2, alias="EQUIMIND_LLM_MAX_RETRIES", ge=0, le=5)
    llm_temperature: float = Field(default=0.2, alias="EQUIMIND_LLM_TEMPERATURE", ge=0.0, le=2.0)
    output_temperature: float = Field(
        default=0.5, alias="EQUIMIND_OUTPUT_TEMPERATURE", ge=0.0, le=2.0
    )

    # Provider Credentials
    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    openai_compatible_base_url: str = Field(default="", alias="OPENAI_COMPATIBLE_BASE_URL")
    openai_compatible_api_key: SecretStr | None = Field(
        default=None, alias="OPENAI_COMPATIBLE_API_KEY"
    )

    # Evaluation & routing
    reports_dir: Path = Field(default=Path("./artifacts/reports"), alias="EQUIMIND_REPORTS_DIR")
    default_routing_mode: RoutingMode = Field(
        default="conditioned", alias="EQUIMIND_DEFAULT_ROUTING_MODE"
    )

    @field_validator("api_key", "active_model_id", "judge_model", "output_model", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "gemini_api_key",
        "openai_api_key",
        "anthropic_api_key",
        "openai_compatible_api_key",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins_raw.split(",") if origin.strip()]

    @property
    def resolved_judge_model(self) -> str:
        return self.judge_model or self.llm_model

    @property
    def resolved_output_model(self) -> str:
        return self.output_model or self.llm_model

    def is_llm_configured(self) -> bool:
        if self.llm_provider == "gemini":
            return self.gemini_api_key is not None
        if self.llm_provider == "openai":
            return self.openai_api_key is not None
        if self.llm_provider == "anthropic":
            return self.anthropic_api_key is not None
        if self.llm_provider == "openai_compatible":
            return bool(self.openai_compatible_base_url.strip())
        return False

    def ensure_directories(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.removeprefix("sqlite:///"))
            if db_path.parent and str(db_path.parent) != ".":
                db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
