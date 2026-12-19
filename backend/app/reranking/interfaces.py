from abc import ABC, abstractmethod
from backend.app.retrieval.schemas import RetrievalResult


class IReranker(ABC):
    """Contract for components that score and reorder retrieval results."""

    @abstractmethod
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def rerank(self, query: str, results: list[RetrievalResult], top_k: int,) -> list[RetrievalResult]:
        raise NotImplementedError
