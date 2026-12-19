import math
from pydantic import BaseModel, Field, field_validator, model_validator

class SparseEmbedding(BaseModel):
    """Application-level schema for sparse embeddings."""

    indices: list[int] = Field(default_factory=list, description="Unique, non-negative indices of non-zero values in the sparse vector.",)
    values: list[float] = Field(default_factory=list, description="Finite floating-point values corresponding to each index.",)

    @field_validator("indices")
    @classmethod
    def validate_indices(cls, v: list[int]) -> list[int]:
        """Ensure indices are unique, non-negative integers (excluding booleans)."""
        if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in v):
            raise ValueError("All indices must be non-negative integers.")

        if len(set(v)) != len(v):
            raise ValueError("Indices must be unique.")

        return v

    @field_validator("values")
    @classmethod
    def validate_values(cls, v: list[float]) -> list[float]:
        """Ensure values are finite floating-point numbers (excluding booleans)."""
        for val in v:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("All values must be finite numbers.")
        return [float(val) for val in v]

    @model_validator(mode="after")
    def validate_equal_length(self) -> "SparseEmbedding":
        """Ensure indices and values have the same length.
        
        Empty sparse vectors (indices=[], values=[]) are currently allowed.
        To reject them, add:
            if not self.indices:
                raise ValueError("Sparse embedding cannot be empty.")
        """
        if len(self.indices) != len(self.values):
            raise ValueError("indices and values must have the same length.")
        return self