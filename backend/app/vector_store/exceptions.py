class VectorStoreError(Exception):
    """A vector database operation failed."""


class VectorStoreConnectionError(VectorStoreError):
    """The Qdrant client could not connect or release resources."""


class CollectionConfigurationError(VectorStoreError):
    """The collection is incompatible with the configured encoder."""
