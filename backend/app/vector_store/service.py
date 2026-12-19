import math
from contextlib import contextmanager
from typing import Any, Iterator
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from backend.app.chunking.schemas import DocumentChunk
from backend.app.embeddings.schemas import SparseEmbedding
from backend.app.vector_store.exceptions import CollectionConfigurationError, VectorStoreError
from backend.app.vector_store.schemas import HybridSearchResult, VectorSearchResult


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
    """Store chunks with named dense and sparse vectors and search them in Qdrant."""

    def __init__(self, client: QdrantClient, vector_size: int, collection_name: str = "enterprise_documents_hybrid", distance: models.Distance = models.Distance.COSINE, model_name: str | None = None, sparse_model_name: str | None = None,) -> None:
        if type(vector_size) is not int or vector_size < 1:
            raise ValueError("vector_size must be a positive integer.")
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name must not be blank.")

        self._client = client
        self._collection_name = collection_name.strip()
        self._vector_size = vector_size
        self._distance = models.Distance(distance)
        self._model_name = model_name
        self._sparse_model_name = sparse_model_name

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
        """Create or validate a collection with dense and sparse named vectors."""
        created = False
        if not self.collection_exists():
            with _operation("create collection"):
                try:
                    created = self._client.create_collection(collection_name=self.collection_name, 
                        vectors_config={
                            "dense": models.VectorParams(
                                size=self.vector_size,
                                distance=self._distance,
                            )
                        },
                        sparse_vectors_config={
                            "sparse": models.SparseVectorParams(
                                modifier=models.Modifier.IDF
                            )
                        },
                        metadata={
                            key: value
                            for key, value in {
                                "model_name": self._model_name,
                                "sparse_model_name": self._sparse_model_name,
                            }.items()
                            if value is not None
                        }
                        or None,
                    )
                except Exception:
                    if not self.collection_exists():
                        raise

        info = self.get_collection_info()
        self._validate_collection(info)
        self._ensure_document_id_index(info)
        return created

    def _ensure_document_id_index(self, info: models.CollectionInfo) -> None:
        index = info.payload_schema.get("document_id")
        if index is None:
            with _operation("index document identifiers"):
                result = self._client.create_payload_index(collection_name=self.collection_name, field_name="document_id", field_schema=models.PayloadSchemaType.KEYWORD, wait=True,)
                self._confirm(result)
        elif index.data_type != models.PayloadSchemaType.KEYWORD:
            raise CollectionConfigurationError("document_id requires a keyword index.")

    def _validate_collection(self, info: models.CollectionInfo) -> None:
        vectors = info.config.params.vectors
        if not isinstance(vectors, dict):
            raise CollectionConfigurationError(
                f"{self.collection_name} requires named dense and sparse vectors."
            )

        dense = vectors.get("dense")
        if not isinstance(dense, models.VectorParams):
            raise CollectionConfigurationError("The collection requires a named 'dense' vector.")
        if dense.size != self.vector_size or dense.distance != self._distance:
            raise CollectionConfigurationError(
                f"{self.collection_name} requires a {self.vector_size}-dimensional "
                f"{self._distance.value} dense vector."
            )

        sparse = info.config.params.sparse_vectors
        if not isinstance(sparse, dict) or not isinstance(
            sparse.get("sparse"), models.SparseVectorParams
        ):
            raise CollectionConfigurationError("The collection requires a named 'sparse' vector.")

        metadata = info.config.metadata or {}
        if self._model_name and metadata.get("model_name") != self._model_name:
            raise CollectionConfigurationError("Embedding model is missing or incompatible.")
        if self._sparse_model_name and metadata.get("sparse_model_name") != self._sparse_model_name:
            raise CollectionConfigurationError("Sparse embedding model is missing or incompatible.")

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

    @staticmethod
    def _validate_sparse_embedding(embedding: SparseEmbedding) -> None:
        if not isinstance(embedding, SparseEmbedding):
            raise TypeError("sparse embedding must be a SparseEmbedding.")
        if len(embedding.indices) != len(embedding.values):
            raise ValueError("Sparse indices and values must have equal lengths.")

    def _to_qdrant_sparse(self, embedding: SparseEmbedding) -> models.SparseVector:
        self._validate_sparse_embedding(embedding)
        return models.SparseVector(indices=embedding.indices, values=embedding.values)

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_embeddings: list[list[float]],
        sparse_embeddings: list[SparseEmbedding],
    ) -> int:
        """Validate and upsert chunks with aligned dense and sparse embeddings."""
        if not len(chunks) == len(dense_embeddings) == len(sparse_embeddings):
            raise ValueError("Expected one dense and one sparse embedding per chunk.")
        if not chunks:
            return 0
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk IDs in batch.")

        points = []
        for chunk, dense, sparse in zip(chunks, dense_embeddings, sparse_embeddings, strict=True):
            if not chunk.document_id.strip() or not chunk.chunk_id.strip():
                raise ValueError("Document and chunk IDs must not be blank.")
            self._validate_vector(dense)
            points.append(
                models.PointStruct(
                    id=self._generate_point_id(chunk.chunk_id),
                    vector={
                        "dense": [float(value) for value in dense],
                        "sparse": self._to_qdrant_sparse(sparse),
                    },
                    payload=chunk.model_dump(mode="json"),
                )
            )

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

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

    @staticmethod
    def _validate_score_threshold(score_threshold: float | None) -> None:
        if score_threshold is not None and (
            type(score_threshold) not in (float, int) or not math.isfinite(score_threshold)
        ):
            raise ValueError("score_threshold must be finite.")

    def delete_document(self, document_id: str) -> None:
        """Remove only points with this exact document ID."""
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must not be blank.")
        selector = models.FilterSelector(filter=self._build_filter({"document_id": document_id}))
        with _operation("delete document"):
            self._confirm(self._client.delete(self.collection_name, points_selector=selector, wait=True))

    def remove_stale_chunks(self, document_id: str, keep_ids: list[str]) -> None:
        """Prune a document only after a confirmed replacement write."""
        if not document_id.strip() or not keep_ids:
            raise ValueError("Replacement requires a document ID and retained chunks.")
        condition = self._build_filter({"document_id": document_id})
        condition.must_not = [models.HasIdCondition(has_id=[self._generate_point_id(key) for key in keep_ids])]
        with _operation("remove stale chunks"):
            self._confirm(self._client.delete(self.collection_name, points_selector=models.FilterSelector(filter=condition), wait=True))

    def dense_search(self, query_vector: list[float], top_k: int = 5, filters: dict[str, Any] | None = None, score_threshold: float | None = None,) -> list[VectorSearchResult]:
        """Search the named dense vector."""
        
        self._validate_vector(query_vector)
        self._validate_top_k(top_k)
        self._validate_score_threshold(score_threshold)
        query_filter = self._build_filter(filters) if filters is not None else None
        with _operation("search dense points"):
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=[float(value) for value in query_vector],
                using="dense",
                query_filter=query_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False,
            )
            return [VectorSearchResult(id=str(point.id), score=point.score, payload=point.payload or {}) for point in response.points]

    def sparse_search(self, query_embedding: SparseEmbedding, top_k: int = 5, filters: dict[str, Any] | None = None,) -> list[VectorSearchResult]:
        """Search the named sparse BM25 vector."""

        self._validate_top_k(top_k)
        query_filter = self._build_filter(filters) if filters is not None else None
        with _operation("search sparse points"):
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=self._to_qdrant_sparse(query_embedding),
                using="sparse",
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            return [VectorSearchResult(id=str(point.id), score=point.score, payload=point.payload or {}) for point in response.points]

    def hybrid_search(self, dense_vector: list[float], sparse_embedding: SparseEmbedding, dense_top_k: int = 30, sparse_top_k: int = 30, top_k: int = 20, filters: dict[str, Any] | None = None,) -> list[HybridSearchResult]:
        """Fuse dense and sparse rankings using Qdrant's native RRF."""
        self._validate_vector(dense_vector)
        self._validate_top_k(dense_top_k)
        self._validate_top_k(sparse_top_k)
        self._validate_top_k(top_k)
        sparse_vector = self._to_qdrant_sparse(sparse_embedding)
        query_filter = self._build_filter(filters) if filters is not None else None

        with _operation("perform hybrid search"):
            response = self._client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(query=[float(value) for value in dense_vector], using="dense", filter=query_filter, limit=dense_top_k),
                    models.Prefetch(query=sparse_vector, using="sparse", filter=query_filter, limit=sparse_top_k),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            return [HybridSearchResult(id=str(point.id), score=point.score, payload=point.payload or {}) for point in response.points]

    def search(self, query_vector: list[float], top_k: int = 5, filters: dict[str, Any] | None = None, score_threshold: float | None = None,) -> list[VectorSearchResult]:
        """Backward-compatible alias for dense_search."""
        return self.dense_search(query_vector, top_k, filters, score_threshold)
