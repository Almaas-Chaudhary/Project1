from collections import deque
from typing import Any
from backend.app.retrieval.interfaces import GraphRetriever, VectorRetriever
from backend.app.retrieval.schemas import (GraphNode, GraphRelationship, GraphSearchResult, RetrievedChunk,)


class FakeVectorRetriever(VectorRetriever):
  """In-memory vector retriever that simulates scoring, filtering, and top-k slicing."""

  def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
    self._chunks = chunks or []

  def search(
      self,
      query: str,
      top_k: int = 5,
      filters: dict[str, Any] | None = None,
  ) -> list[RetrievedChunk]:
    if top_k <= 0:
      raise ValueError("top_k must be a positive integer.")

    if not query.strip():
      return []

    query_terms = set(query.lower().split())
    matched: list[RetrievedChunk] = []

    for chunk in self._chunks:
      # 1. Enforce exact-match metadata filters
      if filters and not all(
          chunk.metadata.get(k) == v for k, v in filters.items()
      ):
        continue

      # 2. Simulate semantic/term overlap scoring
      chunk_terms = set(chunk.text.lower().split())
      overlap = len(query_terms & chunk_terms)
      if overlap == 0:
        continue

      computed_score = round(overlap / len(query_terms), 4)
      computed_score = round(overlap / len(query_terms), 4)
      matched.append(
            chunk.model_copy(update={"score": max(chunk.score, computed_score)})
        )

    # 3. Sort descending by score and enforce top_k ceiling
    matched.sort(key=lambda c: c.score, reverse=True)
    return matched[:top_k]


class FakeGraphRetriever(GraphRetriever):
  """In-memory graph retriever supporting entity lookup and bounded BFS traversal."""

  def __init__(
      self,
      nodes: list[GraphNode] | None = None,
      relationships: list[GraphRelationship] | None = None,
  ) -> None:
    self._nodes = {node.id: node for node in (nodes or [])}
    self._relationships = relationships or []

  def search(
      self,
      query: str,
      entities: list[str] | None = None,
      max_depth: int = 2,
  ) -> GraphSearchResult:
    if max_depth < 0:
      raise ValueError("max_depth cannot be negative.")

    if not query.strip() and not entities:
      return GraphSearchResult()

    # 1. Seed starting nodes from explicit entities, falling back to query term match
    seed_ids: set[str] = set()
    if entities:
      normalized_entities = {e.lower() for e in entities}
      for node in self._nodes.values():
        node_name = str(node.properties.get("name", "")).lower()
        if (
            node.id.lower() in normalized_entities
            or node_name in normalized_entities
        ):
          seed_ids.add(node.id)
    else:
      query_lower = query.lower()
      for node in self._nodes.values():
        node_name = str(node.properties.get("name", "")).lower()
        if node_name and node_name in query_lower:
          seed_ids.add(node.id)

    if not seed_ids:
      return GraphSearchResult()

    # 2. Bounded breadth-first traversal up to max_depth hops
    visited_node_ids: set[str] = set(seed_ids)
    collected_relationships: list[GraphRelationship] = []
    queue: deque[tuple[str, int]] = deque(
        (node_id, 0) for node_id in seed_ids
    )

    while queue:
      current_id, depth = queue.popleft()
      if depth >= max_depth:
        continue

      for rel in self._relationships:
        if rel.source_id == current_id and rel.target_id in self._nodes:
          collected_relationships.append(rel)
          if rel.target_id not in visited_node_ids:
            visited_node_ids.add(rel.target_id)
            queue.append((rel.target_id, depth + 1))

    result_nodes = [self._nodes[nid] for nid in sorted(visited_node_ids)]
    source_ids = sorted({str(node.properties["source_id"]) for node in result_nodes if "source_id" in node.properties})

    return GraphSearchResult(
        nodes=result_nodes,
        relationships=collected_relationships,
        source_ids=source_ids,
    )