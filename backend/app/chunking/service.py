import hashlib
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking.interfaces import TextChunker
from app.chunking.schemas import ChunkMetadata, DocumentChunk
from app.ingestion.schemas import ParsedDocument


class RecursiveTextChunker(TextChunker):
    """
    Splits ParsedDocuments into overlapping character chunks using
    LangChain's RecursiveCharacterTextSplitter while preserving offsets and page lineage.
    """

    DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", " ", ""]

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120, separators: list[str] | None = None,) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

        self._splitter = RecursiveCharacterTextSplitter(chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
            add_start_index=True,
        )

    def split(self, document: ParsedDocument) -> list[DocumentChunk]:
        """Splits a ParsedDocument into standardized DocumentChunks."""
        text = document.content
        if not text or not text.strip():
            return []

        raw_extra = dict(document.metadata.extra)
        page_spans: list[dict[str, int]] = raw_extra.pop("page_spans", [])

        lc_docs = self._splitter.create_documents([text])
        chunks: list[DocumentChunk] = []
        search_cursor = 0

        for lc_doc in lc_docs:
            chunk_text = lc_doc.page_content
            if not chunk_text.strip():
                continue

            start_char = lc_doc.metadata.get("start_index", -1)
            if start_char is None or start_char < 0:
                found_idx = text.find(chunk_text, search_cursor)
                start_char = found_idx if found_idx != -1 else max(0, search_cursor)

            end_char = start_char + len(chunk_text)
            search_cursor = max(search_cursor, end_char - self.chunk_overlap)

            overlapping_pages = self._resolve_pages(start_char, end_char, page_spans)
            primary_page = overlapping_pages[0] if overlapping_pages else None

            chunk_id = self._generate_chunk_id(
                document_id=document.document_id,
                chunk_index=len(chunks),
                content=chunk_text,
            )

            chunk_metadata = ChunkMetadata(
                filename=document.metadata.filename,
                file_type=document.metadata.file_type,
                source=document.metadata.source,
                page_number=primary_page,
                page_numbers=overlapping_pages,
                start_char=start_char,
                end_char=end_char,
                extra=raw_extra,
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    content=chunk_text,
                    chunk_index=len(chunks),
                    metadata=chunk_metadata,
                )
            )

        return chunks

    @staticmethod
    def _generate_chunk_id(document_id: str, chunk_index: int, content: str) -> str:
        """
        Generates a deterministic, collision-resistant chunk identifier.
        Format: <document_id>:chunk_<index>:<short_hash>
        """
        content_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
        return f"{document_id}:chunk_{chunk_index:04d}:{content_digest}"

    @staticmethod
    def _resolve_pages(start_char: int, end_char: int, page_spans: list[dict[str, Any]],) -> list[int]:
        """
        Returns sorted unique page numbers whose character range intersects [start_char, end_char).
        Expected span format: {"page": int, "start": int, "end": int}
        """
        if not page_spans:
            return []

        pages: list[int] = []
        for span in page_spans:
            page_num = span.get("page")
            span_start = span.get("start")
            span_end = span.get("end")
            if page_num is None or span_start is None or span_end is None:
                continue

            if start_char < span_end and end_char > span_start:
                pages.append(int(page_num))

        return sorted(set(pages))