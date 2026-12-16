import math
from sentence_transformers import SentenceTransformer
from backend.app.embeddings.interfaces import EmbedDocuments, EmbedQuery


class EmbeddingError(Exception):
    """Raised when model initialization, encoding, or output validation fails."""


class SentenceTransformerEmbedder(EmbedDocuments, EmbedQuery):
    """Encode documents and queries with one reusable Sentence Transformer model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 32, normalize_embeddings: bool = True, device: str | None = None,) -> None:
        self._validate_text(model_name, "model_name")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not isinstance(normalize_embeddings, bool):
            raise TypeError("normalize_embeddings must be a boolean.")
        if device is not None:
            self._validate_text(device, "device")

        self._model_name = model_name.strip()
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device.strip() if device is not None else None

        try:
            self._model = SentenceTransformer(self._model_name, device=self.device)
            dimensions = self._model.get_embedding_dimension()
        except Exception as exc:
            raise EmbeddingError(f"Failed to initialize model {self._model_name}.") from exc

        if type(dimensions) is not int or dimensions < 1:
            raise EmbeddingError("Model must report a positive integer embedding dimension.")
        self._dimensions = dimensions

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""
        return self._model_name

    @property
    def dimensions(self) -> int:
        """Return the expected number of values per vector."""
        return self._dimensions

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Return one vector per document in input order, or an empty list for no documents."""

        if not isinstance(documents, list):
            raise TypeError("documents must be a list of strings.")
        if not documents:
            return []
        for index, document in enumerate(documents):
            self._validate_text(document, f"documents[{index}]")

        try:
            vectors = self._model.encode_document(documents, batch_size=self.batch_size, normalize_embeddings=self.normalize_embeddings, convert_to_numpy=True,).tolist()
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode {len(documents)} documents.") from exc

        if not isinstance(vectors, list) or len(vectors) != len(documents):
            raise EmbeddingError(f"Expected one vector for each of {len(documents)} documents.")
        for index, vector in enumerate(vectors):
            self._validate_vector(vector, f"documents[{index}]")
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Return a single vector using the model's query-specific encoding."""

        self._validate_text(query, "query")
        try:
            vector = self._model.encode_query(query, normalize_embeddings=self.normalize_embeddings, convert_to_numpy=True,).tolist()
        except Exception as exc:
            raise EmbeddingError("Failed to encode query.") from exc

        self._validate_vector(vector, "query")
        return vector

    @staticmethod
    def _validate_text(text: str, field: str) -> None:
        if not isinstance(text, str):
            raise TypeError(f"{field} must be a string.")
        if not text.strip():
            raise ValueError(f"{field} must not be blank.")

    def _validate_vector(self, vector: list[float], field: str) -> None:
        if not isinstance(vector, list) or len(vector) != self.dimensions:
            raise EmbeddingError(f"Expected {self.dimensions} values for {field}.")
        if not all(isinstance(value, float) and math.isfinite(value) for value in vector):
            raise EmbeddingError(f"Expected finite floats for {field}.")
