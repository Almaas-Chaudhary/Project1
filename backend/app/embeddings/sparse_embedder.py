from fastembed import SparseTextEmbedding

from backend.app.embeddings.interfaces import ISparseEmbeddingModel
from backend.app.embeddings.schemas import SparseEmbedding


class SparseEmbeddingError(Exception):
    """Raised when sparse embedding generation or conversion fails."""


class BM25Embedder(ISparseEmbeddingModel):
    """Concrete implementation of ISparseEmbeddingModel using FastEmbed's BM25 model."""

    def __init__(self, model_name: str = "Qdrant/bm25", batch_size: int = 32,) -> None:

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self._model_name = model_name.strip()
        self._batch_size = batch_size

        try:
            self._model = SparseTextEmbedding(model_name=self._model_name)
        except Exception as exc:
            raise SparseEmbeddingError(
                f"Failed to initialize sparse embedding model '{self._model_name}': {exc}"
            ) from exc

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def _convert_embedding(self, embedding: object) -> SparseEmbedding:
        """Convert a FastEmbed SparseEmbedding to the application-level schema."""
        try:
            raw_indices = getattr(embedding, "indices")
            raw_values = getattr(embedding, "values")
            indices = raw_indices.tolist() if hasattr(raw_indices, "tolist") else list(raw_indices)
            values = raw_values.tolist() if hasattr(raw_values, "tolist") else list(raw_values)
            return SparseEmbedding(indices=indices, values=values)
        except Exception as exc:
            raise SparseEmbeddingError(f"Failed to convert sparse embedding: {exc}") from exc

    def embed_documents(self, documents: list[str]) -> list[SparseEmbedding]:
        """Embed a list of documents into sparse vector representations."""
        if not isinstance(documents, list):
            raise TypeError("documents must be a list of strings.")
        if not documents:
            return []

        for idx, doc in enumerate(documents):
            if not isinstance(doc, str) or not doc.strip():
                raise ValueError(f"Document at index {idx} must be a non-blank string.")

        try:
            raw_embeddings = list(self._model.embed(documents, batch_size=self._batch_size))
        except Exception as exc:
            raise SparseEmbeddingError(f"Failed to embed documents: {exc}") from exc

        if len(raw_embeddings) != len(documents):
            raise SparseEmbeddingError(
                f"Expected {len(documents)} sparse embeddings, got {len(raw_embeddings)}."
            )
        return [self._convert_embedding(emb) for emb in raw_embeddings]

    def embed_query(self, query: str) -> SparseEmbedding:
        """Embed a single query into a sparse vector representation."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-blank string.")

        try:
            raw_embedding = next(self._model.query_embed(query))
        except Exception as exc:
            raise SparseEmbeddingError(f"Failed to embed query: {exc}") from exc

        return self._convert_embedding(raw_embedding)
