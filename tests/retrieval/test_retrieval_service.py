from unittest.mock import Mock

import pytest

from backend.app.retrieval.schemas import RetrievalResult
from backend.app.retrieval.service import RetrievalService


def result(chunk_id: str, score: float) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id="doc-1",
        content=f"content-{chunk_id}",
        score=score,
        fusion_score=score,
    )


def test_retrieve_with_reranking_returns_final_results():
    retriever = Mock()
    reranker = Mock()
    candidates = [result("c1", 0.03), result("c2", 0.02)]
    final = [result("c2", 8.0)]
    retriever.search.return_value = candidates
    reranker.rerank.return_value = final
    service = RetrievalService(retriever, reranker, fusion_top_k=20)

    response = service.retrieve("q", top_k=1, filters={"document_id": "doc-1"})

    assert response.results == final
    assert response.total_results == 1
    assert response.retrieval_strategy == "hybrid"
    assert response.reranking_enabled is True
    assert response.latency_ms >= 0
    retriever.search.assert_called_once_with(
        query="q", top_k=20, filters={"document_id": "doc-1"}
    )
    reranker.rerank.assert_called_once_with("q", candidates, 1)


def test_retrieve_without_reranking_slices_candidates():
    retriever = Mock()
    reranker = Mock()
    candidates = [result("c1", 0.03), result("c2", 0.02)]
    retriever.search.return_value = candidates
    service = RetrievalService(retriever, reranker, fusion_top_k=20)

    response = service.retrieve("q", top_k=1, rerank=False)

    assert response.results == candidates[:1]
    assert response.reranking_enabled is False
    reranker.rerank.assert_not_called()


def test_disabled_reranking_does_not_require_reranker():
    retriever = Mock()
    retriever.search.return_value = [result("c1", 0.03)]
    service = RetrievalService(retriever, None, enable_reranking=False)

    response = service.retrieve("q", rerank=False)

    assert response.results[0].chunk_id == "c1"
    assert response.reranking_enabled is False


def test_enabled_reranking_requires_reranker():
    retriever = Mock()
    retriever.search.return_value = [result("c1", 0.03)]
    service = RetrievalService(retriever, None, enable_reranking=True)

    with pytest.raises(RuntimeError, match="no reranker"):
        service.retrieve("q", rerank=True)


@pytest.mark.parametrize("query", ["", "  ", None])
def test_invalid_query_is_rejected(query):
    service = RetrievalService(Mock(), None, enable_reranking=False)
    with pytest.raises((TypeError, ValueError)):
        service.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_invalid_top_k_is_rejected(top_k):
    service = RetrievalService(Mock(), None, enable_reranking=False)
    with pytest.raises(ValueError):
        service.retrieve("q", top_k=top_k)

