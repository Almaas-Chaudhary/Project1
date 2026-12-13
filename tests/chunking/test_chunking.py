import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.chunking.interfaces import TextChunker
from app.chunking.schemas import DocumentChunk
from app.chunking.service import RecursiveTextChunker
from app.ingestion.schemas import DocumentMetadata, ParsedDocument


@pytest.fixture
def make_document():
    """Factory fixture for building ParsedDocument instances cleanly."""

    def _factory(
        content: str,
        document_id: str = "doc_001",
        filename: str = "architecture.pdf",
        file_type: str = "pdf",
        source: str = "/uploads/architecture.pdf",
        page_count: int | None = None,
        extra: dict | None = None,
    ) -> ParsedDocument:
        return ParsedDocument(
            document_id=document_id,
            content=content,
            metadata=DocumentMetadata(
                filename=filename,
                file_type=file_type,
                source=source,
                page_count=page_count,
                extra=extra or {},
            ),
        )

    return _factory


class TestRecursiveTextChunker:
    def test_implements_text_chunker_interface(self) -> None:
        chunker = RecursiveTextChunker()
        assert isinstance(chunker, TextChunker)

    def test_invalid_overlap_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            RecursiveTextChunker(chunk_size=100, chunk_overlap=100)

        with pytest.raises(ValueError, match="chunk_overlap"):
            RecursiveTextChunker(chunk_size=100, chunk_overlap=150)

    @pytest.mark.parametrize("empty_content", ["", "   ", "\n\n\t  \n"])
    def test_empty_and_whitespace_documents_return_empty_list(
        self, make_document, empty_content: str
    ) -> None:
        chunker = RecursiveTextChunker()
        doc = make_document(content=empty_content)

        chunks = chunker.split(doc)

        assert chunks == []

    def test_short_document_produces_single_chunk(self, make_document) -> None:
        chunker = RecursiveTextChunker(chunk_size=800, chunk_overlap=120)
        text = "Retrieval-Augmented Generation grounds LLM answers in external documents."
        doc = make_document(content=text, document_id="doc_short")

        chunks = chunker.split(doc)

        assert len(chunks) == 1
        chunk = chunks[0]
        assert isinstance(chunk, DocumentChunk)
        assert chunk.content == text
        assert chunk.chunk_index == 0
        assert chunk.document_id == "doc_short"
        assert chunk.metadata.start_char == 0
        assert chunk.metadata.end_char == len(text)

    def test_long_document_splits_into_multiple_chunks(self, make_document) -> None:
        chunker = RecursiveTextChunker(chunk_size=200, chunk_overlap=40)
        paragraphs = [
            f"Paragraph {i}: This section explains distributed indexing strategies and vector similarity search."
            for i in range(15)
        ]
        long_text = "\n\n".join(paragraphs)
        doc = make_document(content=long_text, document_id="doc_long")

        chunks = chunker.split(doc)

        assert len(chunks) > 1
        reconstructed_start = chunks[0].content[:30]
        reconstructed_end = chunks[-1].content[-30:]
        assert long_text.startswith(reconstructed_start)
        assert long_text.endswith(reconstructed_end)

    def test_overlapping_chunks_share_boundary_text(self, make_document) -> None:
        chunk_size = 150
        chunk_overlap = 40
        chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # Continuous text without paragraph breaks to force overlapping windows
        sentences = [f"Sentence number {i} contains factual context for retrieval." for i in range(20)]
        text = " ".join(sentences)
        doc = make_document(content=text)

        chunks = chunker.split(doc)
        assert len(chunks) >= 3

        for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
            # Character offset ranges must overlap
            assert next_chunk.metadata.start_char < prev_chunk.metadata.end_char
            # Trailing text of previous chunk must match leading text of next chunk
            overlap_len = prev_chunk.metadata.end_char - next_chunk.metadata.start_char
            assert overlap_len > 0
            assert prev_chunk.content[-overlap_len:] == next_chunk.content[:overlap_len]

    def test_sequential_chunk_indices_and_unique_deterministic_ids(self, make_document) -> None:
        chunker = RecursiveTextChunker(chunk_size=120, chunk_overlap=20)
        text = "\n\n".join([f"Block {i} with sample text content." for i in range(12)])
        doc = make_document(content=text, document_id="doc_seq_99")

        chunks_run_1 = chunker.split(doc)
        chunks_run_2 = chunker.split(doc)

        assert len(chunks_run_1) > 1
        assert [c.chunk_index for c in chunks_run_1] == list(range(len(chunks_run_1)))

        chunk_ids = [c.chunk_id for c in chunks_run_1]
        assert len(set(chunk_ids)) == len(chunks_run_1)
        assert chunk_ids == [c.chunk_id for c in chunks_run_2]

    def test_document_id_preserved_on_every_chunk(self, make_document) -> None:
        chunker = RecursiveTextChunker(chunk_size=100, chunk_overlap=15)
        text = "Word " * 120
        doc = make_document(content=text.strip(), document_id="parent_doc_xyz")

        chunks = chunker.split(doc)

        assert len(chunks) > 1
        assert all(chunk.document_id == "parent_doc_xyz" for chunk in chunks)

    def test_metadata_and_page_spans_preservation(self, make_document) -> None:
        chunker = RecursiveTextChunker(chunk_size=100, chunk_overlap=20)
        page_1 = "Page one introduces the system goals and ingestion pipeline."
        page_2 = "Page two details chunking parameters and vector storage."
        separator = "\n\n"
        full_text = f"{page_1}{separator}{page_2}"

        page_spans = [
            {"page": 1, "start": 0, "end": len(page_1)},
            {"page": 2, "start": len(page_1) + len(separator), "end": len(full_text)},
        ]

        doc = make_document(
            content=full_text,
            filename="specs.pdf",
            file_type="PDF",  # Normalized to 'pdf' by DocumentMetadata
            source="s3://bucket/specs.pdf",
            page_count=2,
            extra={"author": "Engineering", "checksum": "abc123", "page_spans": page_spans},
        )

        chunks = chunker.split(doc)
        assert len(chunks) >= 2

        for chunk in chunks:
            assert chunk.metadata.filename == "specs.pdf"
            assert chunk.metadata.file_type == "pdf"
            assert chunk.metadata.source == "s3://bucket/specs.pdf"
            assert chunk.metadata.extra == {"author": "Engineering", "checksum": "abc123"}
            assert "page_spans" not in chunk.metadata.extra
            assert full_text[chunk.metadata.start_char : chunk.metadata.end_char] == chunk.content

        # First chunk should resolve to page 1; last chunk should include page 2
        assert 1 in chunks[0].metadata.page_numbers
        assert chunks[0].metadata.page_number == chunks[0].metadata.page_numbers[0]
        assert 2 in chunks[-1].metadata.page_numbers

    def test_no_unintended_empty_chunks_with_heavy_whitespace(self, make_document) -> None:
        chunker = RecursiveTextChunker(chunk_size=100, chunk_overlap=10)
        noisy_text = (
            "\n\n\n\nFirst valid paragraph.\n\n\n\n\n"
            "     \n\n\n"
            "Second valid paragraph with extra spacing.\n\n\n\n"
            "   \t   \n\n"
            "Third valid paragraph."
        )
        doc = make_document(content=noisy_text)

        chunks = chunker.split(doc)

        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.content != ""
            assert chunk.content.strip() != ""

    def test_chunk_size_limits_respecting_separator_behavior(self, make_document) -> None:
        chunk_size = 120
        chunk_overlap = 20
        chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # Mix of normal prose and a long unbroken token without spaces
        unbroken_token = "x" * 260
        text = (
            "Short intro sentence.\n\n"
            "Another paragraph of moderate length that splits cleanly on spaces.\n\n"
            f"{unbroken_token}\n\n"
            "Closing sentence after the unbroken block."
        )
        doc = make_document(content=text)

        chunks = chunker.split(doc)

        assert len(chunks) > 1
        # RecursiveCharacterTextSplitter falls back to "" (character-level) when higher-priority
        # separators cannot break a token below chunk_size, enforcing len(chunk) <= chunk_size.
        for chunk in chunks:
            assert len(chunk.content) <= chunk_size