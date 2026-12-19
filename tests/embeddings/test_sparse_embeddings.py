from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.app.embeddings.schemas import SparseEmbedding
from backend.app.embeddings.sparse_embedder import BM25Embedder, SparseEmbeddingError


def raw_embedding(indices: list[int], values: list[float]) -> SimpleNamespace:
    return SimpleNamespace(indices=indices, values=values)


@pytest.fixture
def sparse_model():
    with patch("backend.app.embeddings.sparse_embedder.SparseTextEmbedding") as factory:
        yield factory


def test_document_batch_embeddings_preserve_order(sparse_model):
    sparse_model.return_value.embed.return_value = iter(
        [raw_embedding([1], [0.5]), raw_embedding([4, 8], [1.0, 2.0])]
    )

    embedder = BM25Embedder(model_name="test-bm25", batch_size=4)
    results = embedder.embed_documents(["first", "second"])

    assert results == [
        SparseEmbedding(indices=[1], values=[0.5]),
        SparseEmbedding(indices=[4, 8], values=[1.0, 2.0]),
    ]
    sparse_model.return_value.embed.assert_called_once_with(
        ["first", "second"], batch_size=4
    )


def test_query_embedding_uses_query_embed(sparse_model):
    sparse_model.return_value.query_embed.return_value = iter(
        [raw_embedding([12, 20], [0.25, 1.5])]
    )

    result = BM25Embedder().embed_query("what is qdrant")

    assert result == SparseEmbedding(indices=[12, 20], values=[0.25, 1.5])
    sparse_model.return_value.query_embed.assert_called_once_with("what is qdrant")


def test_empty_document_batch_does_not_call_model(sparse_model):
    assert BM25Embedder().embed_documents([]) == []
    sparse_model.return_value.embed.assert_not_called()


@pytest.mark.parametrize("documents", [[""], ["  "], ["valid", ""]])
def test_blank_documents_are_rejected(sparse_model, documents):
    with pytest.raises(ValueError):
        BM25Embedder().embed_documents(documents)
    sparse_model.return_value.embed.assert_not_called()


def test_blank_query_is_rejected(sparse_model):
    with pytest.raises(ValueError):
        BM25Embedder().embed_query(" ")
    sparse_model.return_value.query_embed.assert_not_called()


def test_wrong_document_embedding_count_is_rejected(sparse_model):
    sparse_model.return_value.embed.return_value = iter([raw_embedding([1], [1.0])])

    with pytest.raises(SparseEmbeddingError, match="Expected 2 sparse embeddings"):
        BM25Embedder().embed_documents(["one", "two"])

