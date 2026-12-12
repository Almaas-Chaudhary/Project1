import csv
import hashlib
from io import StringIO
from pathlib import Path
from ingestion.exceptions import DocumentParsingError, InvalidDocumentError
from ingestion.interfaces import DocumentParser
from ingestion.schemas import DocumentMetadata, ParsedDocument


class CSVParser(DocumentParser):
  """Concrete parser for CSV (.csv) tabular files using the standard library."""

  def parse(self, file_path: str | Path) -> ParsedDocument:
    path = Path(file_path)

    try:
      raw_bytes = path.read_bytes()
    except OSError as exc:
      raise DocumentParsingError(f"Cannot read CSV '{path.name}': {exc}", file_path=path) from exc

    if not raw_bytes:
      raise InvalidDocumentError(f"CSV file '{path.name}' is empty.", file_path=path)

    try:
      decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
      raise DocumentParsingError(
          f"CSV '{path.name}' is not valid UTF-8: {exc}",
          file_path=path,
      ) from exc

    try:
      reader = csv.DictReader(StringIO(decoded))
      if not reader.fieldnames:
        raise InvalidDocumentError(f"CSV '{path.name}' has no header row.", file_path=path)

      formatted_rows: list[str] = []
      for idx, row in enumerate(reader, start=1):
        pairs = [
            f"{col.strip()}: {val.strip()}"
            for col, val in row.items()
            if col and val is not None and val.strip()
        ]
        if pairs:
          formatted_rows.append(f"Row {idx} | " + ", ".join(pairs))

      if not formatted_rows:
        raise InvalidDocumentError(f"CSV '{path.name}' contains no data rows.", file_path=path)

      return ParsedDocument(
          document_id=hashlib.sha256(raw_bytes).hexdigest(),
          content="\n".join(formatted_rows),
          metadata=DocumentMetadata(
              filename=path.name,
              file_type="csv",
              source=str(path),
              page_count=None,
              extra={
                  "columns": [c.strip() for c in reader.fieldnames if c],
                  "row_count": len(formatted_rows),
              },
          ),
      )
    except (InvalidDocumentError, DocumentParsingError):
      raise
    except csv.Error as exc:
      raise DocumentParsingError(f"Malformed CSV '{path.name}': {exc}", file_path=path) from exc
    except Exception as exc:
      raise DocumentParsingError(
          f"Unexpected error parsing CSV '{path.name}': {exc}",
          file_path=path,
      ) from exc