from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration settings loaded from environment variables or a .env file.
    """
    APP_NAME: str = "enterprise Rag Fastapi"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: Literal["development", "staging", "production", "testing"] = "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache #Ensures Settings() is instantiated and validated only once on the first call, returning the cached object on every subsequent call across your app.
def get_settings() -> Settings:
    """
    Create and cache the Settings instance so it is only loaded once.
    """
    return Settings()