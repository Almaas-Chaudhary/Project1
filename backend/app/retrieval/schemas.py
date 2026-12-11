from typing import Any
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
  """Standardized result from a vector store search (e.g., Qdrant)."""

  id: str = Field(..., description="Unique identifier for the document chunk")
  text: str = Field(..., description="Text content of the retrieved chunk")
  score: float = Field(..., description="Similarity score from vector search")
  metadata: dict[str, Any] = Field(
      default_factory=dict, description="Arbitrary chunk metadata"
  )


class GraphNode(BaseModel):
  """Represents a single entity/node in a knowledge graph (e.g., Neo4j)."""

  id: str = Field(..., description="Unique node identifier")
  label: str = Field(
      ..., description="Primary node label or type (e.g., 'Person', 'Document')"
  )
  properties: dict[str, Any] = Field(
      default_factory=dict, description="Key-value attributes of the node"
  )


class GraphRelationship(BaseModel):
  """Represents a directed edge between two nodes in a knowledge graph."""

  source_id: str = Field(..., description="ID of the origin node")
  target_id: str = Field(..., description="ID of the destination node")
  relationship_type: str = Field(
      ..., description="Edge type (e.g., 'MENTIONS', 'WORKS_AT')"
  )
  properties: dict[str, Any] = Field(
      default_factory=dict,
      description="Key-value attributes of the relationship",
  )


class GraphSearchResult(BaseModel):
  """Standardized subgraph returned from a graph retriever."""

  nodes: list[GraphNode] = Field(
      default_factory=list, description="Matched and traversed nodes"
  )
  relationships: list[GraphRelationship] = Field(
      default_factory=list,
      description="Edges connecting the retrieved nodes",
  )
  source_ids: list[str] = Field(
      default_factory=list,
      description="Provenance IDs linking graph elements back to source documents",
  )