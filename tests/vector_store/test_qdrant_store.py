import os
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient, models

from backend.app.chunking.schemas import ChunkMetadata, DocumentChunk
from backend.app.vector_store.exceptions import CollectionConfigurationError, VectorStoreError
from backend.app.vector_store.service import QdrantVectorStore

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect.*")


def chunk(key):
    return DocumentChunk(
        chunk_id=f"{key}:chunk_0000:abc", document_id=key, content=key, chunk_index=0,
        metadata=ChunkMetadata(filename=key, file_type="pdf", source="disk",
                               page_number=1, start_char=0, end_char=1),
    )


@pytest.fixture
def store():
    client = QdrantClient(":memory:")
    service = QdrantVectorStore(client, 2)
    assert service.create_collection()
    yield service
    client.close()


def exercise(store):
    assert store.collection_exists()
    assert not store.create_collection()
    chunks = [chunk("a"), chunk("b")]
    for _ in range(2):
        assert store.upsert_chunks(chunks, [[1, 0], [0, 1]]) == 2
    hits = store.search([1, 0])
    assert len(hits) == 2
    assert UUID(hits[0].id).version == 5
    assert hits[0].payload == chunks[0].model_dump(mode="json")
    assert store.search([1, 0], top_k=1) == hits[:1]
    assert store.search([1, 0], score_threshold=0.5) == hits[:1]
    assert store.search([1, 0], filters={"metadata.page_number": 1, "document_id": "b"}) == hits[1:]
    assert not store.search([1, 0], filters={"metadata.file_type": "txt"})
    store.delete_document("a")
    store.delete_document("a")
    assert store.search([1, 0]) == hits[1:]


def test_round_trip(store):
    exercise(store)


@pytest.mark.skipif(not os.getenv("QDRANT_TEST_URL"), reason="Set QDRANT_TEST_URL for live test")
def test_live_qdrant():
    client = QdrantClient(url=os.environ["QDRANT_TEST_URL"])
    name = f"test_rag_{uuid4().hex}"
    service = QdrantVectorStore(client, 2, name, model_name="test")
    try:
        assert service.create_collection()
        assert "document_id" in service.get_collection_info().payload_schema
        exercise(service)
    finally:
        client.delete_collection(name)
        client.close()


@pytest.mark.parametrize("vector", [[], [1], [0, 0], [1, float("nan")], [1, float("inf")]])
def test_bad_batch_writes_nothing(store, vector):
    with pytest.raises(ValueError):
        store.upsert_chunks([chunk("a"), chunk("b")], [[1, 0], vector])
    with pytest.raises(ValueError):
        store.search(vector)
    assert not store.search([1, 0])


def test_invalid_operations(store):
    assert store.upsert_chunks([], []) == 0
    with pytest.raises(ValueError):
        store.upsert_chunks([chunk("a")], [])
    with pytest.raises(ValueError):
        store.upsert_chunks([chunk("a")] * 2, [[1, 0]] * 2)
    with pytest.raises(ValueError):
        store.delete_document(" ")
    with pytest.raises(ValueError):
        store.search([1, 0], top_k=0)
    with pytest.raises(ValueError):
        store.search([1, 0], filters={"key": []})


def test_configuration_mismatch():
    client = QdrantClient(":memory:")
    QdrantVectorStore(client, 2, model_name="first").create_collection()
    for service in (
        QdrantVectorStore(client, 3),
        QdrantVectorStore(client, 2, distance=models.Distance.DOT),
        QdrantVectorStore(client, 2, model_name="other"),
    ):
        with pytest.raises(CollectionConfigurationError):
            service.create_collection()
    client.close()


def test_connection_failure_is_not_missing_collection():
    client = Mock()
    client.collection_exists.side_effect = OSError()
    with pytest.raises(VectorStoreError):
        QdrantVectorStore(client, 2).collection_exists()
