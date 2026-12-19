from unittest.mock import patch

import pytest

from backend.app.reranking.cross_encoder import CrossEncoderReranker
from backend.app.retrieval.schemas import RetrievalResult


def result(chunk_id: str, content: str, fusion_score: float) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id="doc-1",
        content=content,
        score=fusion_score,
        fusion_score=fusion_score,
    )


@pytest.fixture
def model_factory():
    with patch("backend.app.reranking.cross_encoder.CrossEncoder") as factory:
        yield factory


def test_score_pairs_preserves_order_and_batch_size(model_factory):
    model_factory.return_value.predict.return_value = [0.4, -1.2]
    reranker = CrossEncoderReranker(batch_size=8)

    scores = reranker.score_pairs([("query", "first"), ("query", "second")])

    assert scores == [0.4, -1.2]
    model_factory.return_value.predict.assert_called_once_with(
        [("query", "first"), ("query", "second")],
        batch_size=8,
        show_progress_bar=False,
    )


def test_rerank_sorts_and_preserves_fusion_score(model_factory):
    model_factory.return_value.predict.return_value = [-0.5, 4.0, 1.2]
    reranker = CrossEncoderReranker()
    candidates = [
        result("c1", "first", 0.03),
        result("c2", "second", 0.02),
        result("c3", "third", 0.01),
    ]

    reranked = reranker.rerank("query", candidates, top_k=2)

    assert [item.chunk_id for item in reranked] == ["c2", "c3"]
    assert [item.rerank_score for item in reranked] == [4.0, 1.2]
    assert [item.fusion_score for item in reranked] == [0.02, 0.01]
    assert [item.score for item in reranked] == [4.0, 1.2]
    assert candidates[0].rerank_score is None


def test_rerank_empty_results(model_factory):
    reranker = CrossEncoderReranker()

    assert reranker.rerank("query", [], top_k=5) == []
    model_factory.return_value.predict.assert_not_called()


@pytest.mark.parametrize("pairs", [None, [("query",)], [("", "document")], [("query", " ")]])
def test_score_pairs_validates_input(model_factory, pairs):
    reranker = CrossEncoderReranker()
    with pytest.raises((TypeError, ValueError)):
        reranker.score_pairs(pairs)

