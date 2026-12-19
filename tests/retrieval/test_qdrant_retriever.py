from unittest.mock import Mock

import pytest

from backend.app.embeddings.schemas import SparseEmbedding
from backend.app.retrieval.qdrant_retriever import QdrantRetriever
from backend.app.vector_store.exceptions import VectorStoreError
from backend.app.vector_store.schemas import HybridSearchResult


VALID_PAYLOAD = {
    "chunk_id": "c1",
    "document_id": "doc-1",
    "content": "Qdrant is a vector database.",
    "chunk_index": 0,
    "metadata": {
        "filename": "qdrant.txt",
        "file_type": "txt",
        "source": "tests",
        "start_char": 0,
        "end_char": 29,
    },
}


def make_retriever():
    dense, sparse, store = Mock(), Mock(), Mock()
    dense.embed_query.return_value = [1.0, 0.0]
    sparse.embed_query.return_value = SparseEmbedding(indices=[1], values=[1.0])
    return QdrantRetriever(dense, sparse, store), dense, sparse, store


def test_hybrid_search_contract():
    retriever, dense, sparse, store = make_retriever()
    store.hybrid_search.return_value = [
        HybridSearchResult(id="point-1", score=0.03, payload=VALID_PAYLOAD)
    ]

    results = retriever.search("Qdrant", top_k=3, filters={"document_id": "doc-1"})

    assert results[0].chunk_id == "c1"
    assert results[0].content == VALID_PAYLOAD["content"]
    assert results[0].fusion_score == 0.03
    dense.embed_query.assert_called_once_with("Qdrant")
    sparse.embed_query.assert_called_once_with("Qdrant")
    store.hybrid_search.assert_called_once_with(
        dense_vector=[1.0, 0.0],
        sparse_embedding=SparseEmbedding(indices=[1], values=[1.0]),
        dense_top_k=30,
        sparse_top_k=30,
        top_k=3,
        filters={"document_id": "doc-1"},
    )


def test_dense_and_sparse_search_are_independently_available():
    retriever, _, _, store = make_retriever()
    store.dense_search.return_value = []
    store.sparse_search.return_value = []

    assert retriever.dense_search("q", top_k=2) == []
    assert retriever.sparse_search("q", top_k=2) == []
    store.dense_search.assert_called_once_with([1.0, 0.0], 2, None, None)
    store.sparse_search.assert_called_once_with(
        SparseEmbedding(indices=[1], values=[1.0]), 2, None
    )


def test_invalid_payload_is_wrapped():
    retriever, _, _, store = make_retriever()
    store.hybrid_search.return_value = [
        HybridSearchResult(id="point-1", score=0.03, payload={})
    ]

    with pytest.raises(VectorStoreError, match="Invalid chunk payload"):
        retriever.search("q")


@pytest.mark.parametrize("query", ["", " ", None])
def test_invalid_query_is_rejected(query):
    retriever, _, _, _ = make_retriever()
    with pytest.raises((TypeError, ValueError)):
        retriever.search(query)


def test_invalid_top_k_is_rejected():
    retriever, dense, sparse, _ = make_retriever()
    with pytest.raises(ValueError):
        retriever.search("q", top_k=0)
    dense.embed_query.assert_not_called()
    sparse.embed_query.assert_not_called()
