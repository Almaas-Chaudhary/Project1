from typing import Any

from pydantic import ValidationError

from backend.app.chunking.schemas import DocumentChunk
from backend.app.embeddings.interfaces import EmbedQuery, ISparseEmbeddingModel
from backend.app.retrieval.interfaces import ITextRetriever
from backend.app.retrieval.schemas import RetrievalResult
from backend.app.vector_store.exceptions import VectorStoreError
from backend.app.vector_store.schemas import HybridSearchResult, VectorSearchResult
from backend.app.vector_store.service import QdrantVectorStore


class QdrantRetriever(ITextRetriever):
    """Generate query embeddings, run Qdrant searches, and format chunk results."""

    def __init__(
        self,
        dense_embedder: EmbedQuery,
        sparse_embedder: ISparseEmbeddingModel,
        store: QdrantVectorStore,
        dense_top_k: int = 30,
        sparse_top_k: int = 30,
        fusion_top_k: int = 20,
    ) -> None:
        for name, value in {
            "dense_top_k": dense_top_k,
            "sparse_top_k": sparse_top_k,
            "fusion_top_k": fusion_top_k,
        }.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._store = store
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._fusion_top_k = fusion_top_k

    def search(self, query: str, top_k: int | None = None, filters: dict[str, Any] | None = None,) -> list[RetrievalResult]:
        """Run dense+sparse retrieval and return RRF-ranked candidates."""

        self._validate_query(query)
        candidate_limit = self._fusion_top_k if top_k is None else top_k
        self._validate_top_k(candidate_limit)
        dense_vector = self._dense_embedder.embed_query(query)
        sparse_embedding = self._sparse_embedder.embed_query(query)
        results = self._store.hybrid_search(
            dense_vector=dense_vector,
            sparse_embedding=sparse_embedding,
            dense_top_k=self._dense_top_k,
            sparse_top_k=self._sparse_top_k,
            top_k=candidate_limit,
            filters=filters,
        )
        return self._format_results(results)

    def dense_search(self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None, score_threshold: float | None = None,) -> list[RetrievalResult]:
        self._validate_query(query)
        self._validate_top_k(top_k)
        vector = self._dense_embedder.embed_query(query)
        results = self._store.dense_search(vector, top_k, filters, score_threshold)
        return self._format_results(results)

    def sparse_search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        self._validate_query(query)
        self._validate_top_k(top_k)
        embedding = self._sparse_embedder.embed_query(query)
        results = self._store.sparse_search(embedding, top_k, filters)
        return self._format_results(results)

    def _format_results(
        self,
        results: list[VectorSearchResult | HybridSearchResult],
    ) -> list[RetrievalResult]:
        formatted: list[RetrievalResult] = []
        for hit in results:
            try:
                chunk = DocumentChunk.model_validate(hit.payload)
            except ValidationError as exc:
                raise VectorStoreError(f"Invalid chunk payload for point {hit.id}.") from exc

            metadata = {
                **chunk.metadata.model_dump(),
                "chunk_index": chunk.chunk_index,
                "point_id": hit.id,
            }
            formatted.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    content=chunk.content,
                    score=hit.score,
                    fusion_score=hit.score if isinstance(hit, HybridSearchResult) else None,
                    metadata=metadata,
                )
            )
        return formatted

    @staticmethod
    def _validate_query(query: str) -> None:
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if not query.strip():
            raise ValueError("query must not be blank.")

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
