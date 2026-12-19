from time import perf_counter
from typing import Any

from backend.app.reranking.interfaces import IReranker
from backend.app.retrieval.interfaces import ITextRetriever
from backend.app.retrieval.schemas import RetrievalResponse


class RetrievalService:
    """Orchestrate hybrid retrieval, optional reranking, and response creation."""

    def __init__(self, retriever: ITextRetriever, reranker: IReranker | None, fusion_top_k: int = 20, enable_reranking: bool = True,) -> None:
        if type(fusion_top_k) is not int or fusion_top_k < 1:
            raise ValueError("fusion_top_k must be a positive integer.")
        if not isinstance(enable_reranking, bool):
            raise TypeError("enable_reranking must be a boolean.")
        self._retriever = retriever
        self._reranker = reranker
        self._fusion_top_k = fusion_top_k
        self._enable_reranking = enable_reranking

    def retrieve(self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None, rerank: bool = True,) -> RetrievalResponse:
        """Retrieve hybrid candidates, optionally rerank them, and return final evidence."""
        
        self._validate_query(query)
        self._validate_top_k(top_k)
        if not isinstance(rerank, bool):
            raise TypeError("rerank must be a boolean.")

        started_at = perf_counter()
        candidates = self._retriever.search(
            query=query,
            top_k=self._fusion_top_k,
            filters=filters,
        )

        reranking_enabled = rerank and self._enable_reranking
        if reranking_enabled:
            if self._reranker is None:
                raise RuntimeError("Reranking is enabled but no reranker is configured.")
            results = self._reranker.rerank(query, candidates, top_k)
        else:
            results = candidates[:top_k]

        latency_ms = (perf_counter() - started_at) * 1000
        return RetrievalResponse(
            query=query,
            results=results,
            total_results=len(results),
            retrieval_strategy="hybrid",
            reranking_enabled=reranking_enabled,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _validate_query(query: str) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
