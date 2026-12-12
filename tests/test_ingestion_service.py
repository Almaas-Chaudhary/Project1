import sys
from pathlib import Path
import pytest

# Allow `from ingestion...` imports when running pytest from project root
BACKEND_APP_DIR = Path(__file__).resolve().parent.parent / "backend" / "app"
if str(BACKEND_APP_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_APP_DIR))

from ingestion.exceptions import (
    DocumentParsingError,
    InvalidDocumentError,
    UnsupportedFileTypeError,
)
from ingestion.factory import ParserFactory
from ingestion.interfaces import DocumentParser
from ingestion.parsers.csv_parser import CSVParser
from ingestion.parsers.docx_parser import DOCXParser
from ingestion.parsers.excel_parser import ExcelParser
from ingestion.parsers.markdown_parser import MarkdownParser
from ingestion.parsers.pdf_parser import PDFParser
from ingestion.parsers.text_parser import TextParser
from ingestion.schemas import DocumentMetadata, IngestionResult, ParsedDocument
from ingestion.service import IngestionService


class StubParser(DocumentParser):
    """Configurable test parser that returns a fixed document or raises an error."""

    def __init__(
        self,
        *,
        content: str = "Extracted sample content.",
        page_count: int | None = 3,
        error: Exception | None = None,
    ) -> None:
        self._content = content
        self._page_count = page_count
        self._error = error
        self.called_with: list[Path] = []

    def parse(self, file_path: str | Path) -> ParsedDocument:
        path = Path(file_path)
        self.called_with.append(path)
        if self._error is not None:
            raise self._error

        ext = path.suffix.lstrip(".").lower() or "txt"
        return ParsedDocument(
            document_id=f"doc-{path.stem}",
            content=self._content,
            metadata=DocumentMetadata(
                filename=path.name,
                file_type=ext,
                source=str(path),
                page_count=self._page_count,
            ),
        )


class FakeParserFactory(ParserFactory):
    """Test factory that skips loading all concrete parsers and routes to stubs."""

    def __init__(self, parsers: dict[str, DocumentParser]) -> None:
        self._parsers = parsers


# ---------------------------------------------------------------------------
# 1. Correct parser selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("extension", "expected_cls"),
    [
        ("pdf", PDFParser),
        (".PDF", PDFParser),
        ("docx", DOCXParser),
        ("csv", CSVParser),
        ("xlsx", ExcelParser),
        ("xlsm", ExcelParser),
        ("md", MarkdownParser),
        ("markdown", MarkdownParser),
        ("txt", TextParser),
    ],
)
def test_parser_factory_selects_expected_parser(
    extension: str, expected_cls: type[DocumentParser]
) -> None:
    factory = ParserFactory()
    parser = factory.get_parser(extension)
    assert isinstance(parser, expected_cls)


def test_ingestion_service_routes_to_matching_parser(tmp_path: Path) -> None:
    pdf_parser = StubParser(content="Policy text", page_count=3)
    txt_parser = StubParser(content="Plain text", page_count=None)
    factory = FakeParserFactory({"pdf": pdf_parser, "txt": txt_parser})
    service = IngestionService(parser_factory=factory)

    sample_file = tmp_path / "leave_policy.PDF"
    sample_file.write_bytes(b"%PDF-1.4 fake content")

    result = service.ingest(sample_file)

    assert result.success is True
    assert pdf_parser.called_with == [sample_file]
    assert txt_parser.called_with == []


# ---------------------------------------------------------------------------
# 2. Unsupported file extension
# ---------------------------------------------------------------------------


def test_unsupported_file_extension(tmp_path: Path) -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    service = IngestionService(parser_factory=factory)

    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"PK\x03\x04dummy")

    result = service.ingest(bad_file)

    assert isinstance(result, IngestionResult)
    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert "Unsupported file type" in result.error


def test_file_without_extension(tmp_path: Path) -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    service = IngestionService(parser_factory=factory)

    no_ext_file = tmp_path / "README"
    no_ext_file.write_text("hello", encoding="utf-8")

    result = service.ingest(no_ext_file)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert "no file extension" in result.error.lower()


def test_factory_raises_for_unsupported_extension() -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    with pytest.raises(UnsupportedFileTypeError):
        factory.get_parser("exe")


# ---------------------------------------------------------------------------
# 3. File doesn't exist (and non-file path)
# ---------------------------------------------------------------------------


def test_file_does_not_exist(tmp_path: Path) -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    service = IngestionService(parser_factory=factory)

    missing_file = tmp_path / "does_not_exist.txt"
    result = service.ingest(missing_file)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert "does not exist" in result.error.lower()


def test_path_is_directory_not_file(tmp_path: Path) -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    service = IngestionService(parser_factory=factory)

    result = service.ingest(tmp_path)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert "not a regular file" in result.error.lower()


# ---------------------------------------------------------------------------
# 4. File size exceeds limit
# ---------------------------------------------------------------------------


def test_file_size_exceeds_limit(tmp_path: Path) -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    service = IngestionService(parser_factory=factory, max_file_size_bytes=10)

    large_file = tmp_path / "oversized.txt"
    large_file.write_text("0123456789abcdef", encoding="utf-8")  # 16 bytes > 10 bytes

    result = service.ingest(large_file)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert "exceeds maximum allowed size" in result.error.lower()


def test_invalid_max_file_size_raises_value_error() -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    with pytest.raises(ValueError, match="positive integer"):
        IngestionService(parser_factory=factory, max_file_size_bytes=0)


# ---------------------------------------------------------------------------
# 5. Parser throws an exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raised_exc", "expected_substring"),
    [
        (DocumentParsingError("Corrupt PDF stream"), "Corrupt PDF stream"),
        (InvalidDocumentError("Password-protected file"), "Password-protected file"),
        (RuntimeError("Unexpected crash"), "Unexpected ingestion error"),
    ],
)
def test_parser_exception_is_handled_gracefully(
    tmp_path: Path, raised_exc: Exception, expected_substring: str
) -> None:
    failing_parser = StubParser(error=raised_exc)
    factory = FakeParserFactory({"pdf": failing_parser})
    service = IngestionService(parser_factory=factory)

    sample_file = tmp_path / "broken.pdf"
    sample_file.write_bytes(b"%PDF-broken")

    result = service.ingest(sample_file)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert expected_substring in result.error


# ---------------------------------------------------------------------------
# 6. Successful ingestion
# ---------------------------------------------------------------------------


def test_successful_ingestion_returns_expected_result(tmp_path: Path) -> None:
    stub_parser = StubParser(
        content="Employees are entitled to 20 days of annual leave.",
        page_count=3,
    )
    factory = FakeParserFactory({"pdf": stub_parser})
    service = IngestionService(parser_factory=factory)

    sample_file = tmp_path / "leave_policy.pdf"
    sample_file.write_bytes(b"%PDF-1.4 sample bytes")

    result = service.ingest(sample_file)

    assert result.success is True
    assert result.error is None
    assert result.document is not None
    assert result.document.document_id == "doc-leave_policy"
    assert result.document.content == "Employees are entitled to 20 days of annual leave."
    assert result.document.metadata.filename == "leave_policy.pdf"
    assert result.document.metadata.file_type == "pdf"
    assert result.document.metadata.page_count == 3
    assert result.document.metadata.source == str(sample_file)


def test_successful_ingestion_overrides_source_when_provided(tmp_path: Path) -> None:
    factory = FakeParserFactory({"txt": StubParser(content="Handbook content", page_count=None)})
    service = IngestionService(parser_factory=factory)

    sample_file = tmp_path / "handbook.txt"
    sample_file.write_text("Handbook content", encoding="utf-8")

    result = service.ingest(sample_file, source="sharepoint://hr/handbook.txt")

    assert result.success is True
    assert result.document is not None
    assert result.document.metadata.source == "sharepoint://hr/handbook.txt"


# ---------------------------------------------------------------------------
# 7. Empty document handling
# ---------------------------------------------------------------------------


def test_zero_byte_file_returns_failure(tmp_path: Path) -> None:
    factory = FakeParserFactory({"txt": StubParser()})
    service = IngestionService(parser_factory=factory)

    empty_file = tmp_path / "empty.txt"
    empty_file.write_bytes(b"")

    result = service.ingest(empty_file)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert "empty (0 bytes)" in result.error.lower()


def test_whitespace_only_parsed_content_returns_failure(tmp_path: Path) -> None:
    whitespace_parser = StubParser(content="   \n\t  ", page_count=1)
    factory = FakeParserFactory({"pdf": whitespace_parser})
    service = IngestionService(parser_factory=factory)

    blank_pdf = tmp_path / "blank.pdf"
    blank_pdf.write_bytes(b"%PDF-1.4 blank")

    result = service.ingest(blank_pdf)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert "empty content" in result.error.lower()