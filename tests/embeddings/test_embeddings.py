from unittest.mock import patch

import pytest

from backend.app.embeddings.sentence_transformer import EmbeddingError, SentenceTransformerEmbedder


@pytest.fixture
def loader():
    with patch("backend.app.embeddings.sentence_transformer.SentenceTransformer") as factory:
        factory.return_value.get_embedding_dimension.return_value = 2
        yield factory


def test_embedding_paths(loader):
    model = loader.return_value
    vectors = [[0.1, 0.2], [0.3, 0.4]]
    model.encode_document.return_value.tolist.return_value = vectors
    model.encode_query.return_value.tolist.return_value = vectors[0]
    embedder = SentenceTransformerEmbedder("test", 1, False, "cpu")
    assert embedder.model_name == "test"
    assert embedder.dimensions == 2
    assert embedder.embed_documents(["a", "b"]) == vectors
    assert embedder.embed_query("a") == vectors[0]
    loader.assert_called_once_with("test", device="cpu")
    model.encode_document.assert_called_once_with(
        ["a", "b"], batch_size=1, normalize_embeddings=False, convert_to_numpy=True
    )
    model.encode_query.assert_called_once_with("a", normalize_embeddings=False, convert_to_numpy=True)


@pytest.mark.parametrize("options", [
    {"model_name": " "}, {"batch_size": 0}, {"batch_size": True},
    {"device": ""}, {"normalize_embeddings": 1},
])
def test_invalid_configuration(loader, options):
    with pytest.raises((TypeError, ValueError)):
        SentenceTransformerEmbedder(**options)
    loader.assert_not_called()


@pytest.mark.parametrize("dimension", [None, 0, -1, True, 2.5])
def test_invalid_dimensions(loader, dimension):
    loader.return_value.get_embedding_dimension.return_value = dimension
    with pytest.raises(EmbeddingError):
        SentenceTransformerEmbedder()


@pytest.mark.parametrize("text,error", [("", ValueError), ("  ", ValueError), (1, TypeError)])
def test_validate_before_encoding(loader, text, error):
    embedder = SentenceTransformerEmbedder()
    assert embedder.embed_documents([]) == []
    with pytest.raises(error):
        embedder.embed_documents(["valid", text])
    with pytest.raises(error):
        embedder.embed_query(text)
    loader.return_value.encode_document.assert_not_called()
    loader.return_value.encode_query.assert_not_called()


@pytest.mark.parametrize("vector", [
    [], [1.0], [1, 2], [float("nan"), 0.0], [0.0, float("inf")], [[1.0], [2.0]],
])
def test_invalid_vectors(loader, vector):
    model = loader.return_value
    model.encode_document.return_value.tolist.return_value = [vector]
    model.encode_query.return_value.tolist.return_value = vector
    embedder = SentenceTransformerEmbedder()
    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["a"])
    with pytest.raises(EmbeddingError):
        embedder.embed_query("a")


def test_wrong_vector_count(loader):
    loader.return_value.encode_document.return_value.tolist.return_value = [[0.1, 0.2]]
    with pytest.raises(EmbeddingError):
        SentenceTransformerEmbedder().embed_documents(["a", "b"])


def test_model_failures(loader):
    embedder = SentenceTransformerEmbedder()
    loader.return_value.encode_document.side_effect = RuntimeError()
    loader.return_value.encode_query.side_effect = RuntimeError()
    loader.side_effect = RuntimeError()
    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["a"])
    with pytest.raises(EmbeddingError):
        embedder.embed_query("a")
    with pytest.raises(EmbeddingError):
        SentenceTransformerEmbedder()
