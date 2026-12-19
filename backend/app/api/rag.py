from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from qdrant_client.models import Distance

from backend.app.chunking.service import RecursiveTextChunker
from backend.app.core.config import Settings
from backend.app.indexing.service import IndexingService
from backend.app.retrieval.qdrant_retriever import QdrantRetriever
from backend.app.retrieval.service import RetrievalService
from backend.app.vector_store.exceptions import VectorStoreConnectionError
from backend.app.vector_store.qdrant_client import QdrantConnection
from backend.app.vector_store.service import QdrantVectorStore


@asynccontextmanager
async def rag_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Share the model and client across requests and close on startup failure or shutdown."""
    from backend.app.embeddings.sentence_transformer import SentenceTransformerEmbedder
    from backend.app.embeddings.sparse_embedder import BM25Embedder
    from backend.app.reranking.cross_encoder import CrossEncoderReranker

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
        sparse_embedder = BM25Embedder(
            model_name=settings.SPARSE_EMBEDDING_MODEL,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
        )
        store = QdrantVectorStore(
            client=connection.client,
            vector_size=embedder.dimensions,
            collection_name=settings.QDRANT_HYBRID_COLLECTION,
            distance=Distance(settings.QDRANT_DISTANCE),
            model_name=embedder.model_name,
            sparse_model_name=sparse_embedder.model_name,
        )
        store.create_collection()
        reranker = (
            CrossEncoderReranker(
                model_name=settings.RERANKER_MODEL,
                device=settings.EMBEDDING_DEVICE or "cpu",
                batch_size=settings.RERANKER_BATCH_SIZE,
            )
            if settings.ENABLE_RERANKING
            else None
        )
        app.state.dense_embedder = embedder
        app.state.sparse_embedder = sparse_embedder
        app.state.vector_store = store
        app.state.indexing = IndexingService(RecursiveTextChunker(), embedder, sparse_embedder, store)
        app.state.retriever = QdrantRetriever(
            dense_embedder=embedder,
            sparse_embedder=sparse_embedder,
            store=store,
            dense_top_k=settings.DENSE_TOP_K,
            sparse_top_k=settings.SPARSE_TOP_K,
            fusion_top_k=settings.FUSION_TOP_K,
        )
        app.state.reranker = reranker
        app.state.retrieval_service = RetrievalService(
            retriever=app.state.retriever,
            reranker=app.state.reranker,
            fusion_top_k=settings.FUSION_TOP_K,
            enable_reranking=settings.ENABLE_RERANKING,
        )
        yield
    finally:
        connection.close()