import pytest
from backend.app.retrieval.schemas import GraphNode, GraphRelationship, GraphSearchResult
from tests.fakes import FakeGraphRetriever


@pytest.fixture
def sample_graph() -> tuple[list[GraphNode], list[GraphRelationship]]:
  # Chain: Alice (depth 0) -> Acme Corp (depth 1) -> Project Apollo (depth 2) -> Qdrant (depth 3)
  nodes = [
      GraphNode(
          id="n1", label="Person", properties={"name": "Alice", "source_id": "doc_1"}
      ),
      GraphNode(
          id="n2",
          label="Organization",
          properties={"name": "Acme Corp", "source_id": "doc_1"},
      ),
      GraphNode(
          id="n3",
          label="Project",
          properties={"name": "Project Apollo", "source_id": "doc_2"},
      ),
      GraphNode(
          id="n4",
          label="Technology",
          properties={"name": "Qdrant", "source_id": "doc_3"},
      ),
  ]
  relationships = [
      GraphRelationship(
          source_id="n1", target_id="n2", relationship_type="WORKS_AT"
      ),
      GraphRelationship(
          source_id="n2", target_id="n3", relationship_type="OWNS"
      ),
      GraphRelationship(
          source_id="n3", target_id="n4", relationship_type="USES"
      ),
  ]
  return nodes, relationships


def test_normal_search(
    sample_graph: tuple[list[GraphNode], list[GraphRelationship]]
) -> None:
  nodes, rels = sample_graph
  retriever = FakeGraphRetriever(nodes=nodes, relationships=rels)
  result = retriever.search(query="Tell me about Alice", max_depth=1)

  assert isinstance(result, GraphSearchResult)
  assert {n.id for n in result.nodes} == {"n1", "n2"}
  assert len(result.relationships) == 1
  assert result.relationships[0].relationship_type == "WORKS_AT"
  assert result.source_ids == ["doc_1"]


def test_empty_search(
    sample_graph: tuple[list[GraphNode], list[GraphRelationship]]
) -> None:
  nodes, rels = sample_graph
  retriever = FakeGraphRetriever(nodes=nodes, relationships=rels)
  result = retriever.search(
      query="Unknown entity", entities=["Bob"], max_depth=2
  )

  assert isinstance(result, GraphSearchResult)
  assert result.nodes == []
  assert result.relationships == []
  assert result.source_ids == []


def test_entity_based_search(
    sample_graph: tuple[list[GraphNode], list[GraphRelationship]]
) -> None:
  nodes, rels = sample_graph
  retriever = FakeGraphRetriever(nodes=nodes, relationships=rels)
  result = retriever.search(
      query="Where does she work?",
      entities=["Alice"],
      max_depth=1,
  )

  assert {n.id for n in result.nodes} == {"n1", "n2"}


def test_max_depth(
    sample_graph: tuple[list[GraphNode], list[GraphRelationship]]
) -> None:
  nodes, rels = sample_graph
  retriever = FakeGraphRetriever(nodes=nodes, relationships=rels)

  depth_0 = retriever.search(query="Alice", entities=["Alice"], max_depth=0)
  assert {n.id for n in depth_0.nodes} == {"n1"}
  assert depth_0.relationships == []

  depth_2 = retriever.search(query="Alice", entities=["Alice"], max_depth=2)
  assert {n.id for n in depth_2.nodes} == {"n1", "n2", "n3"}
  assert "n4" not in {n.id for n in depth_2.nodes}
  assert len(depth_2.relationships) == 2


@pytest.mark.parametrize("invalid_depth", [-1, -5])
def test_invalid_depth(
    sample_graph: tuple[list[GraphNode], list[GraphRelationship]],
    invalid_depth: int,
) -> None:
  nodes, rels = sample_graph
  retriever = FakeGraphRetriever(nodes=nodes, relationships=rels)

  with pytest.raises(ValueError, match="max_depth"):
    retriever.search(query="Alice", entities=["Alice"], max_depth=invalid_depth)

##run this command .\.venv\Scripts\python.exe -m pytest tests/test_vector_retrieval.py tests/test_graph_retrieval.py -v