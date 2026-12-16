from typing import Any

from pydantic import ValidationError

from backend.app.chunking.schemas import DocumentChunk
from backend.app.embeddings.interfaces import EmbedQuery
from backend.app.retrieval.interfaces import VectorRetriever
from backend.app.retrieval.schemas import RetrievedChunk
from backend.app.vector_store.exceptions import VectorStoreError
from backend.app.vector_store.service import QdrantVectorStore


class QdrantRetriever(VectorRetriever):
    """Encode text queries and restore chunk identity and provenance from ranked points."""

    def __init__(self, embedder: EmbedQuery, store: QdrantVectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def search(
        self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if not query.strip():
            return []

        vector = self._embedder.embed_query(query)
        results = []
        for hit in self._store.search(vector, top_k, filters, score_threshold):
            try:
                chunk = DocumentChunk.model_validate(hit.payload)
            except ValidationError as exc:
                raise VectorStoreError(f"Invalid chunk payload for point {hit.id}.") from exc
            results.append(RetrievedChunk(
                id=chunk.chunk_id,
                text=chunk.content,
                score=hit.score,
                metadata={
                    **chunk.metadata.model_dump(),
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "point_id": hit.id,
                },
            ))
        return results
