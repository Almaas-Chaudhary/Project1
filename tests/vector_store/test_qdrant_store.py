import os
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient, models

from backend.app.chunking.schemas import ChunkMetadata, DocumentChunk
from backend.app.embeddings.schemas import SparseEmbedding
from backend.app.vector_store.exceptions import CollectionConfigurationError, VectorStoreError
from backend.app.vector_store.service import QdrantVectorStore


pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect.*")


def chunk(key: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{key}:chunk_0000:abc",
        document_id=key,
        content=key,
        chunk_index=0,
        metadata=ChunkMetadata(
            filename=key,
            file_type="pdf",
            source="disk",
            page_number=1,
            start_char=0,
            end_char=1,
        ),
    )


def sparse(value: float = 1.0) -> SparseEmbedding:
    return SparseEmbedding(indices=[1], values=[value])


@pytest.fixture
def store():
    client = QdrantClient(":memory:")
    service = QdrantVectorStore(client, 2)
    assert service.create_collection()
    yield service
    client.close()


def test_hybrid_round_trip(store):
    chunks = [chunk("a"), chunk("b")]
    dense = [[1.0, 0.0], [0.0, 1.0]]
    sparse_vectors = [sparse(1.0), sparse(2.0)]

    assert store.collection_exists()
    assert not store.create_collection()
    assert store.upsert_chunks(chunks, dense, sparse_vectors) == 2

    dense_hits = store.dense_search([1.0, 0.0])
    sparse_hits = store.sparse_search(sparse())
    hybrid_hits = store.hybrid_search([1.0, 0.0], sparse())

    assert len(dense_hits) == 2
    assert len(sparse_hits) == 2
    assert len(hybrid_hits) == 2
    assert UUID(dense_hits[0].id).version == 5
    assert dense_hits[0].payload == chunks[0].model_dump(mode="json")
    assert all(hit.payload for hit in hybrid_hits)


def test_filters_apply_to_searches(store):
    chunks = [chunk("a"), chunk("b")]
    store.upsert_chunks(chunks, [[1.0, 0.0], [0.0, 1.0]], [sparse(), sparse(2.0)])

    dense_hits = store.dense_search(
        [1.0, 0.0], filters={"metadata.page_number": 1, "document_id": "b"}
    )
    sparse_hits = store.sparse_search(sparse(), filters={"document_id": "b"})
    hybrid_hits = store.hybrid_search(
        [1.0, 0.0], sparse(), filters={"document_id": "b"}
    )

    assert len(dense_hits) == 1
    assert len(sparse_hits) == 1
    assert len(hybrid_hits) == 1
    assert dense_hits[0].payload["document_id"] == "b"


@pytest.mark.parametrize("vector", [[], [1.0], [0.0, 0.0], [1.0, float("nan")]])
def test_bad_dense_vectors_write_nothing(store, vector):
    with pytest.raises(ValueError):
        store.upsert_chunks([chunk("a")], [vector], [sparse()])
    with pytest.raises(ValueError):
        store.dense_search(vector)
    assert store.dense_search([1.0, 0.0]) == []


def test_invalid_operations(store):
    assert store.upsert_chunks([], [], []) == 0
    with pytest.raises(ValueError):
        store.upsert_chunks([chunk("a")], [[1.0, 0.0]], [])
    with pytest.raises(ValueError):
        store.upsert_chunks([chunk("a"), chunk("a")], [[1.0, 0.0]] * 2, [sparse()] * 2)
    with pytest.raises(ValueError):
        store.delete_document(" ")
    with pytest.raises(ValueError):
        store.dense_search([1.0, 0.0], top_k=0)
    with pytest.raises(ValueError):
        store.sparse_search(sparse(), filters={"key": []})


def test_remove_stale_chunks(store):
    store.upsert_chunks(
        [chunk("doc:old"), chunk("doc:keep")],
        [[1.0, 0.0], [0.0, 1.0]],
        [sparse(), sparse(2.0)],
    )
    store.remove_stale_chunks("doc:old", ["doc:old:chunk_0000:abc"])
    assert store.collection_exists()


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


@pytest.mark.skipif(not os.getenv("QDRANT_TEST_URL"), reason="Set QDRANT_TEST_URL for live test")
def test_live_qdrant():
    client = QdrantClient(url=os.environ["QDRANT_TEST_URL"])
    name = f"test_rag_{uuid4().hex}"
    service = QdrantVectorStore(client, 2, name, model_name="test")
    try:
        assert service.create_collection()
        assert "document_id" in service.get_collection_info().payload_schema
    finally:
        client.delete_collection(name)
        client.close()
