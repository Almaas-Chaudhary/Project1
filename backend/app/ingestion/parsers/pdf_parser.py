import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PyPdfError
from ingestion.exceptions import DocumentParsingError, InvalidDocumentError
from ingestion.interfaces import DocumentParser
from ingestion.schemas import DocumentMetadata, ParsedDocument


class PDFParser(DocumentParser):
  """Concrete parser for PDF (.pdf) documents using pypdf."""

  def parse(self, file_path: str | Path) -> ParsedDocument:
    path = Path(file_path)

    try:
      raw_bytes = path.read_bytes()
    except OSError as exc:
      raise DocumentParsingError(f"Cannot read PDF '{path.name}': {exc}", file_path=path) from exc

    if not raw_bytes:
      raise InvalidDocumentError(f"PDF file '{path.name}' is empty.", file_path=path)

    try:
      reader = PdfReader(BytesIO(raw_bytes))

      if reader.is_encrypted:
        try:
          decrypted = reader.decrypt("")
        except Exception as exc:
          raise InvalidDocumentError(
              f"PDF '{path.name}' is encrypted and cannot be parsed.",
              file_path=path,
          ) from exc
        if not decrypted:
          raise InvalidDocumentError(
              f"PDF '{path.name}' is encrypted and requires a password.",
              file_path=path,
          )

      page_count = len(reader.pages)
      if page_count == 0:
        raise InvalidDocumentError(f"PDF '{path.name}' contains no pages.", file_path=path)

      page_texts: list[str] = []
      for page in reader.pages:
        extracted = (page.extract_text() or "").strip()
        if extracted:
          page_texts.append(extracted)

      full_text = "\n\n".join(page_texts)
      if not full_text.strip():
        raise InvalidDocumentError(
            f"PDF '{path.name}' contains no extractable text.",
            file_path=path,
        )

      extra_meta: dict[str, Any] = {}
      if reader.metadata:
        for key, attr in (
            ("author", "author"),
            ("title", "title"),
            ("subject", "subject"),
            ("creator", "creator"),
        ):
          val = getattr(reader.metadata, attr, None)
          if isinstance(val, str) and val.strip():
            extra_meta[key] = val.strip()

      return ParsedDocument(
          document_id=hashlib.sha256(raw_bytes).hexdigest(),
          content=full_text,
          metadata=DocumentMetadata(
              filename=path.name,
              file_type="pdf",
              source=str(path),
              page_count=page_count,
              extra=extra_meta,
          ),
      )
    except (InvalidDocumentError, DocumentParsingError):
      raise
    except FileNotDecryptedError as exc:
      raise InvalidDocumentError(
          f"PDF '{path.name}' is encrypted and cannot be decrypted.",
          file_path=path,
      ) from exc
    except PyPdfError as exc:
      raise InvalidDocumentError(
          f"Invalid or corrupted PDF '{path.name}': {exc}",
          file_path=path,
      ) from exc
    except Exception as exc:
      raise DocumentParsingError(
          f"Unexpected error parsing PDF '{path.name}': {exc}",
          file_path=path,
      ) from exc