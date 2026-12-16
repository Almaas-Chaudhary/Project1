from unittest.mock import Mock

import pytest

from backend.app.retrieval.qdrant_retriever import QdrantRetriever
from backend.app.vector_store.exceptions import VectorStoreError


def test_query_contract():
    encoder, store = Mock(), Mock()
    retriever = QdrantRetriever(encoder, store)
    assert retriever.search(" ") == []
    with pytest.raises(ValueError):
        retriever.search("x", top_k=0)
    encoder.embed_query.assert_not_called()
    encoder.embed_query.return_value = [1, 0]
    store.search.return_value = []
    assert retriever.search("x", 3, {"document_id": "a"}) == []
    store.search.assert_called_once_with([1, 0], 3, {"document_id": "a"}, None)
    store.search.return_value = [Mock(payload={})]
    with pytest.raises(VectorStoreError):
        retriever.search("x")


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect.*")
def test_application_lifespan():
    from unittest.mock import patch

    from fastapi.testclient import TestClient
    from qdrant_client import QdrantClient

    from backend.app.core.config import Settings
    from backend.app.main import create_app

    app = create_app(Settings(QDRANT_COLLECTION_NAME="test_lifecycle"))
    with (
        patch("backend.app.api.rag.QdrantConnection") as factory,
        patch("backend.app.embeddings.sentence_transformer.SentenceTransformerEmbedder") as model,
    ):
        connection = factory.return_value
        connection.client = QdrantClient(":memory:")
        connection.close.side_effect = connection.client.close
        model.return_value.dimensions = 2
        model.return_value.model_name = "fake"
        model.return_value.embed_query.return_value = [1, 0]
        with TestClient(app):
            assert app.state.retriever.search("query") == []
            assert app.state.vector_store.vector_size == 2
            connection.close.assert_not_called()
        connection.close.assert_called_once()
        model.assert_called_once()
