from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from qdrant_client.models import Distance

from backend.app.chunking.service import RecursiveTextChunker
from backend.app.core.config import Settings
from backend.app.indexing.service import IndexingService
from backend.app.retrieval.qdrant_retriever import QdrantRetriever
from backend.app.vector_store.exceptions import VectorStoreConnectionError
from backend.app.vector_store.qdrant_client import QdrantConnection
from backend.app.vector_store.service import QdrantVectorStore


@asynccontextmanager
async def rag_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Share the model and client across requests and close on startup failure or shutdown."""
    from backend.app.embeddings.sentence_transformer import SentenceTransformerEmbedder

    settings: Settings = app.state.settings
    key = settings.QDRANT_API_KEY
    connection = QdrantConnection(
        url=settings.QDRANT_URL,
        api_key=key.get_secret_value() if key else None,
        timeout=settings.QDRANT_TIMEOUT,
        prefer_grpc=settings.QDRANT_PREFER_GRPC,
    )
    try:
        if not connection.check_connection():
            raise VectorStoreConnectionError("Qdrant is unavailable.")
        embedder = SentenceTransformerEmbedder(
            model_name=settings.EMBEDDING_MODEL_NAME,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=settings.EMBEDDING_NORMALIZE,
            device=settings.EMBEDDING_DEVICE,
        )
        store = QdrantVectorStore(
            connection.client, embedder.dimensions, settings.QDRANT_COLLECTION_NAME,
            Distance(settings.QDRANT_DISTANCE), embedder.model_name,
        )
        store.create_collection()
        app.state.vector_store = store
        app.state.indexing = IndexingService(RecursiveTextChunker(), embedder, store)
        app.state.retriever = QdrantRetriever(embedder, store)
        yield
    finally:
        connection.close()


def get_indexing_service(request: Request) -> IndexingService:
    return request.app.state.indexing


def get_retriever(request: Request) -> QdrantRetriever:
    return request.app.state.retriever
