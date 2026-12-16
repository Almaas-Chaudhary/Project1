from unittest.mock import patch

import pytest

from backend.app.vector_store.exceptions import VectorStoreConnectionError
from backend.app.vector_store.qdrant_client import QdrantConnection


def test_lifecycle():
    with patch("backend.app.vector_store.qdrant_client.QdrantClient") as factory:
        connection = QdrantConnection()
        client = factory.return_value
        assert connection.client is client
        assert connection.check_connection()
        client.get_collections.side_effect = OSError()
        assert not connection.check_connection()
        connection.close()
        connection.close()
        client.close.assert_called_once()
        with pytest.raises(VectorStoreConnectionError):
            _ = connection.client


@pytest.mark.parametrize("options", [{"url": "invalid"}, {"timeout": 0}])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        QdrantConnection(**options)
