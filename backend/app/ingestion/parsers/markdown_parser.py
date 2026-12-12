import hashlib
import re
from pathlib import Path
from typing import Any
from ingestion.exceptions import DocumentParsingError, InvalidDocumentError
from ingestion.interfaces import DocumentParser
from ingestion.schemas import DocumentMetadata, ParsedDocument

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


class MarkdownParser(DocumentParser):
  """Concrete parser for Markdown (.md, .markdown) files."""

  def parse(self, file_path: str | Path) -> ParsedDocument:
    path = Path(file_path)

    try:
      raw_bytes = path.read_bytes()
    except OSError as exc:
      raise DocumentParsingError(
          f"Cannot read Markdown '{path.name}': {exc}",
          file_path=path,
      ) from exc

    if not raw_bytes:
      raise InvalidDocumentError(f"Markdown file '{path.name}' is empty.", file_path=path)

    try:
      text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
      raise DocumentParsingError(
          f"Markdown '{path.name}' is not valid UTF-8: {exc}",
          file_path=path,
      ) from exc

    extra_meta: dict[str, Any] = {}
    body = text

    # Extract lightweight key: value YAML frontmatter if present
    match = _FRONTMATTER_RE.match(text)
    if match:
      frontmatter_block = match.group(1)
      body = text[match.end() :]
      for line in frontmatter_block.splitlines():
        if ":" in line:
          key, val = line.split(":", 1)
          if key.strip() and val.strip():
            extra_meta[key.strip().lower()] = val.strip().strip("\"'")

    cleaned_body = body.strip()
    if not cleaned_body:
      raise InvalidDocumentError(
          f"Markdown '{path.name}' contains no body content.",
          file_path=path,
      )

    headings = [h.strip() for h in _HEADING_RE.findall(cleaned_body)]
    if headings:
      extra_meta["headings"] = headings

    return ParsedDocument(
        document_id=hashlib.sha256(raw_bytes).hexdigest(),
        content=cleaned_body,
        metadata=DocumentMetadata(
            filename=path.name,
            file_type="md",
            source=str(path),
            page_count=None,
            extra=extra_meta,
        ),
    )