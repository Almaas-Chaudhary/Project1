import pytest
from backend.app.retrieval.schemas import RetrievedChunk
from tests.fakes import FakeVectorRetriever


@pytest.fixture
def sample_chunks() -> list[RetrievedChunk]:
  return [
      RetrievedChunk(
          id="c1",
          text="FastAPI builds high performance Python APIs",
          score=0.90,
          metadata={"topic": "backend", "year": 2025},
      ),
      RetrievedChunk(
          id="c2",
          text="FastAPI dependency injection and Pydantic validation",
          score=0.85,
          metadata={"topic": "backend", "year": 2026},
      ),
      RetrievedChunk(
          id="c3",
          text="FastAPI deployment with Docker containers",
          score=0.75,
          metadata={"topic": "devops", "year": 2026},
      ),
  ]


def test_normal_search(sample_chunks: list[RetrievedChunk]) -> None:
  retriever = FakeVectorRetriever(chunks=sample_chunks)
  results = retriever.search(query="FastAPI Python", top_k=5)

  assert len(results) == 3
  assert all(isinstance(item, RetrievedChunk) for item in results)
  assert results[0].id == "c1"


def test_empty_search(sample_chunks: list[RetrievedChunk]) -> None:
  retriever = FakeVectorRetriever(chunks=sample_chunks)
  results = retriever.search(query="nonexistent quantum topic", top_k=5)

  assert results == []


def test_top_k_limit(sample_chunks: list[RetrievedChunk]) -> None:
  retriever = FakeVectorRetriever(chunks=sample_chunks)
  results = retriever.search(query="FastAPI", top_k=2)

  assert len(results) == 2
  assert [r.id for r in results] == ["c1", "c2"]


def test_metadata_filters(sample_chunks: list[RetrievedChunk]) -> None:
  retriever = FakeVectorRetriever(chunks=sample_chunks)
  results = retriever.search(
      query="FastAPI",
      top_k=5,
      filters={"topic": "backend", "year": 2026},
  )

  assert len(results) == 1
  assert results[0].id == "c2"


@pytest.mark.parametrize("invalid_k", [0, -1, -10])
def test_invalid_top_k(
    sample_chunks: list[RetrievedChunk], invalid_k: int
) -> None:
  retriever = FakeVectorRetriever(chunks=sample_chunks)

  with pytest.raises(ValueError, match="top_k"):
    retriever.search(query="FastAPI", top_k=invalid_k)