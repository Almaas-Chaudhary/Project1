from typing import Any
from pydantic import BaseModel, Field, FiniteFloat

class VectorSearchResult(BaseModel):
    """A ranked point without its stored vector."""

    id: str = Field(min_length=1, description="Qdrant point identifier")
    score: FiniteFloat = Field(description="Similarity score")
    payload: dict[str, Any] = Field(description="Serialized document chunk")

class HybridSearchResult(BaseModel):
    """A ranked point without its stored vector, specifically for sparse embeddings."""

    id: str = Field(min_length=1, description="Qdrant point identifier")
    score: FiniteFloat = Field(description="Similarity score")
    payload: dict[str, Any] = Field(description="Serialized document chunk")

