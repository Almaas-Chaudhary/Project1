from abc import ABC, abstractmethod
from pathlib import Path
from ingestion.schemas import ParsedDocument


class DocumentParser(ABC):
  """Abstract interface that all format-specific document parsers must implement."""

  @abstractmethod
  def parse(self, file_path: str | Path) -> ParsedDocument:
    """Extract text content and metadata from a file into a standardized ParsedDocument.

    Args:
        file_path: Path to the source document on disk.

    Returns:
        A validated ParsedDocument containing deterministic ID, extracted text,
        and normalized DocumentMetadata.

    Raises:
        IngestionError: When the file cannot be read, is empty, or fails format-specific parsing.
    """
    pass