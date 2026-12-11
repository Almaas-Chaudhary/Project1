from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class RetrievalResult:
  id: str
  content: str
  score: float
  metadata: dict[str, Any]


@dataclass
class GraphResult:
  nodes: list[dict[str, Any]]
  relationships: list[dict[str, Any]]


class VectorRetriever(ABC):

  @abstractmethod
  def search(self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None,) -> list[RetrievalResult]:
    pass


class GraphRetriever(ABC):

  @abstractmethod
  def search(self, query: str, entities: list[str] | None = None, max_depth: int = 2) -> GraphResult:
    pass