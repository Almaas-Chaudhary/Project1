from abc import ABC, abstractmethod
from typing import Any
from backend.app.retrieval.schemas import GraphSearchResult, RetrievedChunk, RetrievalResult

class VectorRetriever(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None,) -> list[RetrievedChunk]:
        pass


class ITextRetriever(ABC):
    """Contract for retrievers that return standardized hybrid results."""

    @abstractmethod
    def search(self, query: str, top_k: int = 20, filters: dict[str, Any] | None = None,) -> list[RetrievalResult]:
        raise NotImplementedError


class GraphRetriever(ABC):
    @abstractmethod
    def search(self, query: str, entities: list[str] | None = None, max_depth: int = 2,) -> GraphSearchResult:
        pass
