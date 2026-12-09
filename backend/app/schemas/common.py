from pydantic import BaseModel, Field


class PaginationParams(BaseModel):
    """Reusable pagination query parameters."""

    page: int = Field(default=1, ge=1, description="Page number (1-indexed).")
    page_size: int = Field(
        default=10, ge=1, le=100, description="Items per page (1 to 100)."
    )


class PingResponse(BaseModel):
    """Validated response schema for the system ping endpoint."""

    status: str = "success"
    message: str


class ErrorDetail(BaseModel):
    """Structured error payload."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Standardized API error envelope."""

    success: bool = False
    error: ErrorDetail