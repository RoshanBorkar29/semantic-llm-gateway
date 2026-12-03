"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Gateway runtime settings populated from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = "postgresql://gateway:gateway_secret@localhost:5432/semantic_gateway"

    # Upstream LLM provider keys
    groq_api_key: str = ""
    gemini_api_key: str = ""

    # Semantic cache & shadow evaluation
    default_similarity_threshold: float = Field(default=0.94, ge=0.0, le=1.0)
    shadow_sample_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    embedding_model: str = "all-MiniLM-L6-v2"
    cache_ttl_seconds: int = Field(default=86400, ge=0)

    # Service
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
