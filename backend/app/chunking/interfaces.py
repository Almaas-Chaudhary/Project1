from abc import ABC, abstractmethod
from app.chunking.schemas import DocumentChunk
from app.ingestion.schemas import ParsedDocument


class TextChunker(ABC):
    """Abstract base class defining the contract for all text chunking implementations."""

    @abstractmethod
    def split(self, document: ParsedDocument) -> list[DocumentChunk]:
        """
        Split a ParsedDocument into sequential, metadata-enriched DocumentChunks.

        Args:
            document: Standardized output from the ingestion module.

        Returns:
            Ordered list of DocumentChunk objects linked to document.document_id.
        """
        raise NotImplementedError