"""Abstract base class for the caching layer."""

from abc import ABC, abstractmethod
from typing import Any


class BaseCache(ABC):
    """Contract for a key-value cache (backed by diskcache, not Redis)."""

    @abstractmethod
    def get(self, key: str) -> Any | None:
        """Retrieve a cached value by key, or None if absent."""
        ...

    @abstractmethod
    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Store a value under the given key with optional TTL in seconds."""
        ...

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete a cached value; return True if it existed."""
        ...

    @abstractmethod
    def clear(self) -> int:
        """Clear all cached entries; return the count of entries removed."""
        ...

    @abstractmethod
    def has(self, key: str) -> bool:
        """Check whether a key exists in the cache."""
        ...
