from abc import ABC, abstractmethod

from backend.app.embeddings.schemas import SparseEmbedding


class EmbedDocuments(ABC):
    """Abstract base class defining the contract for document embeddings."""

    @abstractmethod
    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Embed a list of documents into vector representations."""
        raise NotImplementedError


class EmbedQuery(ABC):
    """Abstract base class defining the contract for query embeddings."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single query into a vector representation."""
        raise NotImplementedError

class ISparseEmbeddingModel(ABC):
    """Abstract base class defining the contract for sparse embeddings."""

    @abstractmethod
    def embed_documents(self, documents: list[str]) -> list[SparseEmbedding]:
        """Embed a list of documents into sparse vector representations."""
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, query: str) -> SparseEmbedding:
        """Embed a single query into a sparse vector representation."""
        raise NotImplementedError

    
