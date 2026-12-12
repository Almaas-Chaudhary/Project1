from pathlib import Path
from typing import Any


class IngestionError(Exception):
  """Base exception for all document ingestion and parsing failures."""

  def __init__(self, message: str, *, file_path: str | Path | None = None, details: dict[str, Any] | None = None,) -> None:
    self.message = message
    self.file_path = str(file_path) if file_path is not None else None
    self.details = details or {}
    super().__init__(message)

  def __str__(self) -> str:
    if self.file_path and self.file_path not in self.message:
      return f"{self.message} (file: {self.file_path})"
    return self.message


class UnsupportedFileTypeError(IngestionError):
  """Raised when no parser is registered for a given file extension."""

  def __init__(self, message: str, *, file_type: str | None = None, supported_types: list[str] | None = None, file_path: str | Path | None = None,) -> None:
    self.file_type = file_type
    self.supported_types = supported_types or []
    details: dict[str, Any] = {}
    if file_type is not None:
      details["file_type"] = file_type
    if supported_types is not None:
      details["supported_types"] = supported_types
    super().__init__(message, file_path=file_path, details=details)


class DocumentParsingError(IngestionError):
  """Raised when content extraction fails during parsing."""


class InvalidDocumentError(IngestionError):
  """Raised when a file is corrupt, malformed, encrypted, or contains no valid content."""


class FileSizeLimitError(IngestionError):
  """Raised when a file exceeds the configured maximum allowed size."""

  def __init__(self, message: str, *, file_size: int | None = None, max_size: int | None = None, file_path: str | Path | None = None,) -> None:
    self.file_size = file_size
    self.max_size = max_size
    details: dict[str, Any] = {}
    if file_size is not None:
      details["file_size"] = file_size
    if max_size is not None:
      details["max_size"] = max_size
    super().__init__(message, file_path=file_path, details=details)