import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from ingestion.exceptions import DocumentParsingError, InvalidDocumentError
from ingestion.interfaces import DocumentParser
from ingestion.schemas import DocumentMetadata, ParsedDocument


class DOCXParser(DocumentParser):
  """Concrete parser for Word (.docx) documents using python-docx."""

  def parse(self, file_path: str | Path) -> ParsedDocument:
    path = Path(file_path)

    try:
      raw_bytes = path.read_bytes()
    except OSError as exc:
      raise DocumentParsingError(f"Cannot read DOCX '{path.name}': {exc}", file_path=path) from exc

    if not raw_bytes:
      raise InvalidDocumentError(f"DOCX file '{path.name}' is empty.", file_path=path)

    try:
      doc = Document(BytesIO(raw_bytes))
      blocks: list[str] = []

      for paragraph in doc.paragraphs:
        if paragraph.text.strip():
          blocks.append(paragraph.text.strip())

      for table in doc.tables:
        for row in table.rows:
          row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
          if row_cells:
            blocks.append(" | ".join(row_cells))

      full_text = "\n\n".join(blocks)
      if not full_text.strip():
        raise InvalidDocumentError(
            f"DOCX '{path.name}' contains no extractable text.",
            file_path=path,
        )

      props = doc.core_properties
      extra_meta = {
          key: value
          for key, value in {
              "author": props.author,
              "title": props.title,
              "subject": props.subject,
          }.items()
          if value
      }

      return ParsedDocument(
          document_id=hashlib.sha256(raw_bytes).hexdigest(),
          content=full_text,
          metadata=DocumentMetadata(
              filename=path.name,
              file_type="docx",
              source=str(path),
              page_count=None,  # DOCX pagination is layout-dependent, not stored in XML
              extra=extra_meta,
          ),
      )
    except (InvalidDocumentError, DocumentParsingError):
      raise
    except (PackageNotFoundError, BadZipFile) as exc:
      raise InvalidDocumentError(
          f"Invalid or corrupted DOCX '{path.name}': {exc}",
          file_path=path,
      ) from exc
    except Exception as exc:
      raise DocumentParsingError(
          f"Unexpected error parsing DOCX '{path.name}': {exc}",
          file_path=path,
      ) from exc