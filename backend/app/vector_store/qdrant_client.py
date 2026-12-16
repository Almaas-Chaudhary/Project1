from pydantic import AnyHttpUrl
from qdrant_client import QdrantClient

from backend.app.vector_store.exceptions import VectorStoreConnectionError


class QdrantConnection:
    """Own one client for the lifetime of an application worker."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        timeout: int = 10,
        prefer_grpc: bool = False,
    ) -> None:
        endpoint = AnyHttpUrl(url)
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("Use a Qdrant endpoint without credentials, query or fragment.")
        if type(timeout) is not int or timeout < 1:
            raise ValueError("timeout must be a positive integer.")
        if not isinstance(prefer_grpc, bool):
            raise TypeError("prefer_grpc must be a boolean.")
        self._closed = False
        try:
            self._client = QdrantClient(
                url=str(endpoint), api_key=api_key or None, timeout=timeout, prefer_grpc=prefer_grpc
            )
        except Exception as exc:
            raise VectorStoreConnectionError("Failed to initialize Qdrant.") from exc

    @property
    def client(self) -> QdrantClient:
        if self._closed:
            raise VectorStoreConnectionError("Qdrant connection is closed.")
        return self._client

    def check_connection(self) -> bool:
        """Probe the server without reading document payloads."""
        try:
            self.client.get_collections()
        except Exception:
            return False
        return True

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._client.close()
        except Exception as exc:
            raise VectorStoreConnectionError("Failed to close Qdrant.") from exc
        self._closed = True
