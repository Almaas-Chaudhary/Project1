from functools import lru_cache
from typing import Literal
from pydantic import Field, SecretStr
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
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_COLLECTION_NAME: str = "enterprise_documents"
    QDRANT_TIMEOUT: int = Field(default=10, gt=0)
    QDRANT_PREFER_GRPC: bool = False
    QDRANT_DISTANCE: Literal["Cosine", "Dot", "Euclid", "Manhattan"] = "Cosine"
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = Field(default=32, gt=0)
    EMBEDDING_NORMALIZE: bool = True
    EMBEDDING_DEVICE: str | None = None
    SPARSE_EMBEDDING_MODEL: str = "Qdrant/bm25"
    QDRANT_HYBRID_COLLECTION: str = "enterprise_documents_hybrid"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    DENSE_TOP_K: int = Field(default=30, gt=0)
    SPARSE_TOP_K: int = Field(default=30, gt=0)
    FUSION_TOP_K: int = Field(default=20, gt=0)
    FINAL_TOP_K: int = Field(default=10, gt=0)
    RERANKER_BATCH_SIZE: int = Field(default=16, gt=0)
    ENABLE_RERANKING: bool = True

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
