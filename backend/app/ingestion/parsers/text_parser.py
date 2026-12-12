import hashlib
from pathlib import Path
from ingestion.exceptions import DocumentParsingError, InvalidDocumentError
from ingestion.interfaces import DocumentParser
from ingestion.schemas import DocumentMetadata, ParsedDocument


class TextParser(DocumentParser):
  """Concrete parser for plain-text (.txt) files."""

  def parse(self, file_path: str | Path) -> ParsedDocument:
    path = Path(file_path)

    try:
      raw_bytes = path.read_bytes()
    except OSError as exc:
      raise DocumentParsingError(f"Unable to read file '{path.name}': {exc}", file_path=path) from exc

    if not raw_bytes:
      raise InvalidDocumentError(f"Text file '{path.name}' is empty.", file_path=path)

    try:
      text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
      raise DocumentParsingError(
          f"Invalid UTF-8 encoding in '{path.name}': {exc}",
          file_path=path,
      ) from exc

    if not text.strip():
      raise InvalidDocumentError(
          f"Text file '{path.name}' contains no extractable text.",
          file_path=path,
      )

    document_id = hashlib.sha256(raw_bytes).hexdigest()
    file_type = path.suffix.lstrip(".").lower() or "txt"

    return ParsedDocument(
        document_id=document_id,
        content=text,
        metadata=DocumentMetadata(
            filename=path.name,
            file_type=file_type,
            source=str(path),
            page_count=None,
            extra={"byte_size": len(raw_bytes)},
        ),
    )