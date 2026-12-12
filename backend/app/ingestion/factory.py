from ingestion.exceptions import UnsupportedFileTypeError
from ingestion.interfaces import DocumentParser
from ingestion.parsers.csv_parser import CSVParser
from ingestion.parsers.docx_parser import DOCXParser
from ingestion.parsers.excel_parser import ExcelParser
from ingestion.parsers.markdown_parser import MarkdownParser
from ingestion.parsers.pdf_parser import PDFParser
from ingestion.parsers.text_parser import TextParser


class ParserFactory:
  """Resolves file extensions to their corresponding DocumentParser implementation."""

  def __init__(self) -> None:
    excel_parser = ExcelParser()
    markdown_parser = MarkdownParser()

    self._parsers: dict[str, DocumentParser] = {
        "pdf": PDFParser(),
        "docx": DOCXParser(),
        "csv": CSVParser(),
        "xlsx": excel_parser,
        "xlsm": excel_parser,
        "md": markdown_parser,
        "markdown": markdown_parser,
        "txt": TextParser(),
    }

  def get_parser(self, file_extension: str) -> DocumentParser:
    normalized = file_extension.strip().lstrip(".").lower()
    parser = self._parsers.get(normalized)
    if parser is None:
      raise UnsupportedFileTypeError(f"Unsupported file type: '{file_extension}'")
    return parser

  def supported_extensions(self) -> list[str]:
    """Return sorted list of supported file extensions without leading dots."""
    return sorted(self._parsers.keys())