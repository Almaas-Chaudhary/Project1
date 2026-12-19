import uuid
from typing import Annotated
from fastapi import Depends, Request
from backend.app.core.config import Settings, get_settings
from backend.app.indexing.service import IndexingService
from backend.app.reranking.cross_encoder import CrossEncoderReranker
from backend.app.retrieval.qdrant_retriever import QdrantRetriever
from backend.app.vector_store.service import QdrantVectorStore


def get_app_settings() -> Settings:
    """Provide cached application settings."""
    return get_settings()


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def get_request_id(request: Request) -> str:
    """Retrieve the current request ID from request.state."""
    request_id = getattr(request.state, "request_id", None)
    return request_id if isinstance(request_id, str) and request_id else str(uuid.uuid4())


RequestIdDep = Annotated[str, Depends(get_request_id)]


def get_dense_embedder(request: Request):
    """Retrieve the dense embedder instance from the FastAPI application state."""
    return request.app.state.dense_embedder


def get_sparse_embedder(request: Request):
    """Retrieve the sparse embedder instance from the FastAPI application state."""
    return request.app.state.sparse_embedder


def get_vector_store(request: Request) -> QdrantVectorStore:
    """Retrieve the vector store instance from the FastAPI application state."""
    return request.app.state.vector_store


def get_retriever(request: Request) -> QdrantRetriever:
    """Retrieve the retriever instance from the FastAPI application state."""
    return request.app.state.retriever


def get_reranker(request: Request) -> CrossEncoderReranker | None:
    """Retrieve the reranker instance from the FastAPI application state, if available."""
    return request.app.state.reranker

def get_retrieval_service(request: Request):
    """Retrieve the retrieval service instance from the FastAPI application state."""
    return request.app.state.retrieval_service

def get_indexing_service(request: Request) -> IndexingService:
    return request.app.state.indexing
