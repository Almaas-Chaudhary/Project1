from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from backend.app.api.dependencies import get_retrieval_service
from backend.app.retrieval.schemas import RetrievalResponse
from backend.app.retrieval.service import RetrievalService


rag_router = APIRouter(tags=["RAG"])


class RetrievalRequest(BaseModel):
    """HTTP request body for hybrid document retrieval."""

    query: str = Field(..., min_length=1, description="Question or search text")
    top_k: int = Field(default=5, gt=0, description="Number of final results to return")
    rerank: bool = Field(default=True, description="Whether cross-encoder reranking is enabled")
    filters: dict[str, Any] | None = Field(default=None, description="Optional exact-match metadata filters",)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned


def retrievalRequest(request: RetrievalRequest, retrieval_service: RetrievalService,) -> RetrievalResponse:
    """Delegate a validated HTTP request to the retrieval orchestration service."""

    return retrieval_service.retrieve(query=request.query, top_k=request.top_k, filters=request.filters, rerank=request.rerank,)


@rag_router.post("/retrieve", response_model=RetrievalResponse, summary="Retrieve relevant document chunks",)
def post_retrieve_documents(request: RetrievalRequest, retrieval_service: RetrievalService = Depends(get_retrieval_service),) -> RetrievalResponse:
    """Return evidence chunks for a query without generating an LLM answer."""

    return retrievalRequest(request, retrieval_service)