from types import SimpleNamespace
from unittest.mock import Mock

from backend.app.embeddings.schemas import SparseEmbedding
from backend.app.vector_store.service import QdrantVectorStore


def test_hybrid_search_uses_dense_and_sparse_prefetches():
    client = Mock()
    client.query_points.return_value.points = [
        SimpleNamespace(id="point-1", score=0.03, payload={"chunk_id": "c1"})
    ]
    store = QdrantVectorStore(client, vector_size=2)
    sparse = SparseEmbedding(indices=[4, 9], values=[1.0, 2.0])

    results = store.hybrid_search(
        dense_vector=[1.0, 0.0],
        sparse_embedding=sparse,
        dense_top_k=30,
        sparse_top_k=25,
        top_k=10,
        filters={"document_id": "doc-1"},
    )

    assert len(results) == 1
    call = client.query_points.call_args.kwargs
    assert call["collection_name"] == store.collection_name
    assert call["limit"] == 10
    assert len(call["prefetch"]) == 2
    assert call["prefetch"][0].using == "dense"
    assert call["prefetch"][0].limit == 30
    assert call["prefetch"][1].using == "sparse"
    assert call["prefetch"][1].limit == 25
    assert call["prefetch"][0].filter == call["prefetch"][1].filter


def test_dense_and_sparse_search_use_named_vectors():
    client = Mock()
    client.query_points.return_value.points = []
    store = QdrantVectorStore(client, vector_size=2)
    sparse = SparseEmbedding(indices=[2], values=[1.0])

    store.dense_search([1.0, 0.0], top_k=3)
    assert client.query_points.call_args.kwargs["using"] == "dense"

    store.sparse_search(sparse, top_k=4)
    assert client.query_points.call_args.kwargs["using"] == "sparse"

