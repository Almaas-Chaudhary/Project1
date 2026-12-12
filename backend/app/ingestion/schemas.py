from typing import Any
from pydantic import BaseModel, Field, field_validator, model_validator


class DocumentMetadata(BaseModel):
  """Metadata describing the origin and structural properties of an ingested file."""

  filename: str = Field(..., min_length=1, description="Original filename (e.g., 'report.pdf')")
  file_type: str = Field(..., min_length=1, description="Normalized file extension or type (e.g., 'pdf', 'md')")
  source: str = Field(..., min_length=1, description="Origin path, URI, or upload channel")
  page_count: int | None = Field(default=None, ge=1, description="Total page count for paginated formats; None for unpaginated text",)
  extra: dict[str, Any] = Field(default_factory=dict, description="Format-specific or business-specific metadata (e.g., checksum, author)",)

  @field_validator("file_type")
  @classmethod
  def normalize_file_type(cls, value: str) -> str:
    cleaned = value.strip().lstrip(".").lower()
    if not cleaned:
      raise ValueError("file_type must not be empty.")
    return cleaned


class ParsedDocument(BaseModel):
  """Standardized representation of a parsed document ready for chunking and indexing."""

  document_id: str = Field(..., min_length=1, description="Deterministic/stable identifier derived at ingestion time (e.g., content hash)",)
  content: str = Field(..., description="Full extracted text content of the document")
  metadata: DocumentMetadata = Field(..., description="Associated document metadata")


class IngestionResult(BaseModel):
  """Standardized envelope returned by the ingestion service."""

  success: bool = Field(..., description="Whether document parsing succeeded")
  document: ParsedDocument | None = Field(default=None, description="Parsed document payload when success is True",)
  error: str | None = Field(default=None, description="Human-readable error description when success is False",)

  @model_validator(mode="after") ## after insures that the model is fully constructed before validation
  def validate_outcome_consistency(self) -> "IngestionResult":
    if self.success and self.document is None:
      raise ValueError("document must be provided when success is True.")
    if not self.success and not self.error:
      raise ValueError("error must be provided when success is False.")
    return self