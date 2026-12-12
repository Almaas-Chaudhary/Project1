import hashlib
from pathlib import Path
from zipfile import BadZipFile
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from ingestion.exceptions import DocumentParsingError, InvalidDocumentError
from ingestion.interfaces import DocumentParser
from ingestion.schemas import DocumentMetadata, ParsedDocument


class ExcelParser(DocumentParser):
  """Concrete parser for Excel (.xlsx, .xlsm) workbooks using openpyxl."""

  def parse(self, file_path: str | Path) -> ParsedDocument:
    path = Path(file_path)

    try:
      raw_bytes = path.read_bytes()
    except OSError as exc:
      raise DocumentParsingError(
          f"Cannot read Excel file '{path.name}': {exc}",
          file_path=path,
      ) from exc

    if not raw_bytes:
      raise InvalidDocumentError(f"Excel file '{path.name}' is empty.", file_path=path)

    workbook = None
    try:
      workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
      sheet_sections: list[str] = []
      total_rows = 0

      for sheet_name in workbook.sheetnames:
        sheet = workbook[sheet_name]
        rows_iter = sheet.iter_rows(values_only=True)

        # Find the first non-empty row to use as column headers
        headers: list[str] | None = None
        for row in rows_iter:
          if any(cell is not None and str(cell).strip() for cell in row):
            headers = [
                str(cell).strip() if cell is not None and str(cell).strip() else f"Column_{idx + 1}"
                for idx, cell in enumerate(row)
            ]
            break

        if not headers:
          continue

        formatted_rows: list[str] = []
        for row_idx, row in enumerate(rows_iter, start=1):
          pairs = [
              f"{headers[col_idx]}: {str(cell).strip()}"
              for col_idx, cell in enumerate(row)
              if col_idx < len(headers) and cell is not None and str(cell).strip()
          ]
          if pairs:
            formatted_rows.append(f"Row {row_idx} | " + ", ".join(pairs))

        if formatted_rows:
          total_rows += len(formatted_rows)
          sheet_sections.append(f"[Sheet: {sheet_name}]\n" + "\n".join(formatted_rows))

      if not sheet_sections:
        raise InvalidDocumentError(
            f"Excel file '{path.name}' contains no extractable data rows.",
            file_path=path,
        )

      normalized_ext = path.suffix.lstrip(".").lower() or "xlsx"

      return ParsedDocument(
          document_id=hashlib.sha256(raw_bytes).hexdigest(),
          content="\n\n".join(sheet_sections),
          metadata=DocumentMetadata(
              filename=path.name,
              file_type=normalized_ext,
              source=str(path),
              page_count=len(workbook.sheetnames),
              extra={
                  "sheet_names": list(workbook.sheetnames),
                  "sheet_count": len(workbook.sheetnames),
                  "total_rows": total_rows,
              },
          ),
      )
    except (InvalidDocumentError, DocumentParsingError):
      raise
    except (InvalidFileException, BadZipFile) as exc:
      raise InvalidDocumentError(
          f"Invalid or corrupted Excel file '{path.name}': {exc}",
          file_path=path,
      ) from exc
    except Exception as exc:
      raise DocumentParsingError(
          f"Unexpected error parsing Excel file '{path.name}': {exc}",
          file_path=path,
      ) from exc
    finally:
      if workbook is not None:
        workbook.close()