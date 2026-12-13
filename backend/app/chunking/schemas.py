from typing import Any
from pydantic import BaseModel, Field, model_validator


class ChunkMetadata(BaseModel):
    """Structured metadata preserved and enriched for each document chunk."""

    filename: str = Field(..., min_length=1, description="Original filename from parent document")
    file_type: str = Field(..., min_length=1, description="Normalized file extension (e.g., 'pdf', 'md')")
    source: str = Field(..., min_length=1, description="Origin path, URI, or upload channel")
    page_number: int | None = Field(default=None, ge=1, description="Primary (starting) page number if paginated; None otherwise",)
    page_numbers: list[int] = Field(default_factory=list, description="All page numbers overlapped by this chunk (handles multi-page spans)",)
    start_char: int = Field(..., ge=0, description="Inclusive start character offset in ParsedDocument.content")
    end_char: int = Field(..., ge=0, description="Exclusive end character offset in ParsedDocument.content")
    extra: dict[str, Any] = Field(default_factory=dict, description="Inherited document-level extra metadata (excluding internal span maps)",)

    @model_validator(mode="after")
    def validate_offsets(self) -> "ChunkMetadata":
        if self.end_char < self.start_char:
            raise ValueError("end_char cannot be less than start_char.")
        return self


class DocumentChunk(BaseModel):
    """Standardized chunk unit ready for embedding and vector indexing."""

    chunk_id: str = Field(..., min_length=1, description="Deterministic unique chunk identifier")
    document_id: str = Field(..., min_length=1, description="Parent ParsedDocument.document_id")
    content: str = Field(..., min_length=1, description="Extracted text content of the chunk")
    chunk_index: int = Field(..., ge=0, description="0-based sequential position of the chunk in the document")
    metadata: ChunkMetadata = Field(..., description="Lineage, offset, and source metadata")