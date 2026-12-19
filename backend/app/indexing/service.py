from backend.app.chunking.interfaces import TextChunker
from backend.app.chunking.schemas import DocumentChunk
from backend.app.embeddings.interfaces import EmbedDocuments, ISparseEmbeddingModel
from backend.app.ingestion.schemas import ParsedDocument
from backend.app.vector_store.service import QdrantVectorStore


class IndexingService:
    """Coordinate chunking, document encoding and confirmed writes."""

    def __init__(self, chunker: TextChunker, dense_embedder: EmbedDocuments, sparse_embedder: ISparseEmbeddingModel, store: QdrantVectorStore) -> None:
        self._chunker = chunker
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._store = store

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Upsert a partial batch without removing other chunks."""
        if not chunks:
            return 0
        contents = [chunk.content for chunk in chunks]
        dense_embeddings = self._dense_embedder.embed_documents(contents)
        sparse_embeddings = self._sparse_embedder.embed_documents(contents)
        if len(dense_embeddings) != len(chunks) or len(sparse_embeddings) != len(chunks):
            raise ValueError("Expected one dense and one sparse embedding per chunk.")
        return self._store.upsert_chunks(chunks, dense_embeddings, sparse_embeddings)

    def index_document(self, document: ParsedDocument) -> int:
        """Replace one document by stable ID. Empty input leaves stored data intact."""
        chunks = self._chunker.split(document)
        if any(chunk.document_id != document.document_id for chunk in chunks):
            raise ValueError("Chunk belongs to a different document.")
        count = self.index_chunks(chunks)
        if count:
            self._store.remove_stale_chunks(document.document_id, [c.chunk_id for c in chunks])
        return count
