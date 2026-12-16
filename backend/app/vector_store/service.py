import math
from contextlib import contextmanager
from typing import Any, Iterator
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from backend.app.chunking.schemas import DocumentChunk
from backend.app.vector_store.exceptions import CollectionConfigurationError, VectorStoreError
from backend.app.vector_store.schemas import VectorSearchResult


@contextmanager
def _operation(action: str) -> Iterator[None]:
    """Keep client-specific failures behind the storage boundary."""
    try:
        yield
    except VectorStoreError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Failed to {action} in Qdrant.") from exc


class QdrantVectorStore:
    """Store serialized chunks and search one dense vector per point."""

    def __init__(
        self,
        client: QdrantClient,
        vector_size: int,
        collection_name: str = "enterprise_documents",
        distance: models.Distance = models.Distance.COSINE,
        model_name: str | None = None,
    ) -> None:
        if type(vector_size) is not int or vector_size < 1:
            raise ValueError("vector_size must be a positive integer.")
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name must not be blank.")
        self._client = client
        self._collection_name = collection_name.strip()
        self._vector_size = vector_size
        self._distance = models.Distance(distance)
        self._model_name = model_name

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def vector_size(self) -> int:
        return self._vector_size

    def collection_exists(self) -> bool:
        with _operation("check collection existence"):
            return self._client.collection_exists(self.collection_name)

    def get_collection_info(self) -> models.CollectionInfo:
        with _operation("read collection configuration"):
            return self._client.get_collection(self.collection_name)

    def create_collection(self) -> bool:
        """Ensure compatible storage and return whether this call created it."""
        created = False
        if not self.collection_exists():
            with _operation("create collection"):
                try:
                    created = self._client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=self.vector_size, distance=self._distance
                        ),
                        metadata={"model_name": self._model_name} if self._model_name else None,
                    )
                except Exception:
                    # Another worker may have created the collection after our check.
                    if not self.collection_exists():
                        raise
        info = self.get_collection_info()
        self._validate_collection(info)
        index = info.payload_schema.get("document_id")
        if index is None:
            with _operation("index document identifiers"):
                result = self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="document_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
                self._confirm(result)
        elif index.data_type != models.PayloadSchemaType.KEYWORD:
            raise CollectionConfigurationError("document_id requires a keyword index.")
        return created

    def _validate_collection(self, info: models.CollectionInfo) -> None:
        vectors = info.config.params.vectors
        if not isinstance(vectors, models.VectorParams) or (
            vectors.size != self.vector_size or vectors.distance != self._distance
        ):
            raise CollectionConfigurationError(
                f"{self.collection_name} requires one unnamed {self.vector_size}-dimensional "
                f"{self._distance.value} vector."
            )
        metadata = info.config.metadata or {}
        if self._model_name and metadata.get("model_name") != self._model_name:
            raise CollectionConfigurationError("Embedding model is missing or incompatible.")

    @staticmethod
    def _confirm(result: models.UpdateResult) -> None:
        if result.status != models.UpdateStatus.COMPLETED:
            raise VectorStoreError("Qdrant did not confirm completion.")

    @staticmethod
    def _generate_point_id(chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"enterprise-rag/chunks/{chunk_id}"))

    def _validate_vector(self, vector: list[float]) -> None:
        if not isinstance(vector, list) or len(vector) != self.vector_size:
            raise ValueError(f"Expected {self.vector_size} vector values.")
        if not all(type(v) in (int, float) and math.isfinite(v) for v in vector):
            raise ValueError("Vector values must be finite numbers.")
        if self._distance == models.Distance.COSINE and not any(vector):
            raise ValueError("Cosine distance requires a nonzero vector.")

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Validate the entire batch before writing any points."""
        if len(chunks) != len(embeddings):
            raise ValueError("Expected one embedding per chunk.")
        if not chunks:
            return 0
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk IDs in batch.")
        points = []
        for chunk, vector in zip(chunks, embeddings, strict=True):
            if not chunk.document_id.strip() or not chunk.chunk_id.strip():
                raise ValueError("Document and chunk IDs must not be blank.")
            self._validate_vector(vector)
            points.append(models.PointStruct(
                id=self._generate_point_id(chunk.chunk_id),
                vector=[float(v) for v in vector],
                payload=chunk.model_dump(mode="json"),
            ))
        with _operation("upsert chunks"):
            self._confirm(self._client.upsert(self.collection_name, points=points, wait=True))
        return len(points)

    @staticmethod
    def _build_filter(filters: dict[str, Any]) -> models.Filter:
        if not isinstance(filters, dict):
            raise ValueError("Expected a dictionary of exact matches.")
        conditions = []
        for key, value in filters.items():
            if not isinstance(key, str) or not key.strip() or type(value) not in (str, bool, int):
                raise ValueError("Filters require field names and string, boolean or integer values.")
            conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
        return models.Filter(must=conditions)

    def delete_document(self, document_id: str) -> None:
        """Remove only points with this exact document ID."""
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must not be blank.")
        selector = models.FilterSelector(filter=self._build_filter({"document_id": document_id}))
        with _operation("delete document"):
            self._confirm(self._client.delete(
                self.collection_name, points_selector=selector, wait=True
            ))

    def remove_stale_chunks(self, document_id: str, keep_ids: list[str]) -> None:
        """Prune a document only after a confirmed replacement write."""
        if not document_id.strip() or not keep_ids:
            raise ValueError("Replacement requires a document ID and retained chunks.")
        condition = self._build_filter({"document_id": document_id})
        condition.must_not = [models.HasIdCondition(
            has_id=[self._generate_point_id(key) for key in keep_ids]
        )]
        with _operation("remove stale chunks"):
            self._confirm(self._client.delete(
                self.collection_name, points_selector=models.FilterSelector(filter=condition),
                wait=True,
            ))

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        """Return ranked payloads matching all supplied conditions."""
        self._validate_vector(query_vector)
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if score_threshold is not None and (
            type(score_threshold) not in (float, int) or not math.isfinite(score_threshold)
        ):
            raise ValueError("score_threshold must be finite.")
        query_filter = self._build_filter(filters) if filters is not None else None
        with _operation("search points"):
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=[float(v) for v in query_vector],
                query_filter=query_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False,
            )
            return [
                VectorSearchResult(id=str(point.id), score=point.score, payload=point.payload or {})
                for point in response.points
            ]
