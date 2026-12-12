import logging
import os
from pathlib import Path
from ingestion.exceptions import (DocumentParsingError, FileSizeLimitError, IngestionError, InvalidDocumentError, UnsupportedFileTypeError,)
from ingestion.factory import ParserFactory
from ingestion.schemas import IngestionResult

logger = logging.getLogger(__name__)

DEFAULT_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB


class IngestionService:
  """Central entry point for validating, parsing, and standardizing ingested files."""

  def __init__(self, parser_factory: ParserFactory | None = None, max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,) -> None:
    if max_file_size_bytes <= 0:
      raise ValueError("max_file_size_bytes must be a positive integer.")

    self._factory = parser_factory or ParserFactory()
    self._max_file_size_bytes = max_file_size_bytes

  def ingest(self, file_path: str | Path, source: str | None = None,) -> IngestionResult:
    """Validate a file, select its parser, and return a standardized IngestionResult."""
    path = Path(file_path)

    try:
      # 1. File access checks (missing, non-file, unreadable)
      self._validate_file_access(path)

      # 2. Validation checks (size limit, extension support)
      file_size = self._validate_file_constraints(path)
      extension = self._validate_extension(path)

      # 3. Resolve parser via factory
      parser = self._factory.get_parser(extension)

      # 4. Execute extraction
      logger.info("Starting ingestion for '%s' using %s (%d bytes)", path.name, parser.__class__.__name__, file_size,)
      document = parser.parse(path)

      # Guard: never return success=True when extracted content is empty
      if not document.content or not document.content.strip():
        raise InvalidDocumentError(f"Extraction produced empty content for '{path.name}'.", file_path=path,)

      if source and document.metadata.source != source:
        updated_metadata = document.metadata.model_copy(update={"source": source})
        document = document.model_copy(update={"metadata": updated_metadata})

      logger.info("Successfully ingested '%s' (document_id=%s, chars=%d)", path.name, document.document_id, len(document.content),)
      return IngestionResult(success=True, document=document)

    # Categorized Failure Handling & Logging 

    except (FileNotFoundError, PermissionError, OSError) as exc:
      logger.warning("File access failure for '%s': %s", path, exc)
      return IngestionResult(success=False, error=str(exc))

    except (UnsupportedFileTypeError, FileSizeLimitError) as exc:
      logger.warning("Validation failure for '%s': %s", path.name, exc)
      return IngestionResult(success=False, error=str(exc))

    except InvalidDocumentError as exc:
      logger.error("Invalid or corrupt document '%s': %s", path.name, exc)
      return IngestionResult(success=False, error=str(exc))

    except DocumentParsingError as exc:
      logger.error("Document parsing failure for '%s': %s", path.name, exc)
      return IngestionResult(success=False, error=str(exc))

    except IngestionError as exc:
      logger.error("Ingestion error for '%s': %s", path.name, exc)
      return IngestionResult(success=False, error=str(exc))

    except Exception as exc:
      logger.exception("Unexpected failure while ingesting '%s'", path.name)
      return IngestionResult(
          success=False,
          error=f"Unexpected ingestion error for '{path.name}': {exc}",
      )

  # Private Validation Helpers 

  def _validate_file_access(self, path: Path) -> None:
    if not path.exists():
      raise FileNotFoundError(f"File does not exist: '{path}'")
    if not path.is_file():
      raise InvalidDocumentError(f"Path is not a regular file: '{path}'", file_path=path)
    if not os.access(path, os.R_OK):
      raise PermissionError(f"File is not readable (permission denied): '{path}'")

  def _validate_file_constraints(self, path: Path) -> int:
    file_size = path.stat().st_size
    if file_size == 0:
      raise InvalidDocumentError(f"File '{path.name}' is empty (0 bytes).", file_path=path)
    if file_size > self._max_file_size_bytes:
      raise FileSizeLimitError(
          f"File '{path.name}' exceeds maximum allowed size "
          f"({file_size} bytes > {self._max_file_size_bytes} bytes).",
          file_size=file_size,
          max_size=self._max_file_size_bytes,
          file_path=path,
      )
    return file_size

  def _validate_extension(self, path: Path) -> str:
    extension = path.suffix.lstrip(".").lower()
    if not extension:
      raise UnsupportedFileTypeError(f"File '{path.name}' has no file extension.", file_type="", supported_types=self._factory.supported_extensions(), file_path=path,)
    return extension