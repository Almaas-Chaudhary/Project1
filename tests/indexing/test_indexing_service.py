from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient

from backend.app.chunking.service import RecursiveTextChunker
from backend.app.indexing.service import IndexingService
from backend.app.ingestion.schemas import DocumentMetadata, ParsedDocument
from backend.app.retrieval.qdrant_retriever import QdrantRetriever
from backend.app.vector_store.service import QdrantVectorStore


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect.*")
def test_replace_document():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, 2)
    store.create_collection()
    encoder = Mock()
    encoder.embed_documents.return_value = [[1, 0]]
    encoder.embed_query.return_value = [1, 0]
    service = IndexingService(RecursiveTextChunker(), encoder, store)
    retriever = QdrantRetriever(encoder, store)
    doc = ParsedDocument(document_id="a", content="first", metadata=DocumentMetadata(
        filename="a.txt", file_type="txt", source="disk"
    ))
    assert service.index_document(doc) == 1
    doc.content = "second"
    assert service.index_document(doc) == 1
    assert service.index_chunks([]) == 0
    hits = retriever.search("question")
    assert [hit.text for hit in hits] == ["second"]
    assert hits[0].id.startswith("a:chunk_")
    assert hits[0].metadata["document_id"] == "a"
    assert hits[0].metadata["filename"] == "a.txt"
    client.close()
