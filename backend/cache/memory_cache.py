"""In-memory cache implementation.

The default cache for tests and single-process runs. Deep-copies values on
store and fetch so a caller mutating a returned dict cannot corrupt the entry.
"""

from __future__ import annotations

import copy
import time
from typing import Any

from backend.interfaces.base_cache import BaseCache


class InMemoryCache(BaseCache):
    """A process-local key-value cache with optional per-entry TTL."""

    def __init__(self) -> None:
        # value, expiry epoch (None = no expiry)
        self._store: dict[str, tuple[Any, float | None]] = {}

    def _expired(self, key: str) -> bool:
        entry = self._store.get(key)
        if entry is None:
            return True
        _, expiry = entry
        if expiry is not None and time.monotonic() > expiry:
            del self._store[key]
            return True
        return False

    def get(self, key: str) -> Any | None:
        if self._expired(key):
            return None
        return copy.deepcopy(self._store[key][0])

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        expiry = time.monotonic() + ttl if ttl else None
        self._store[key] = (copy.deepcopy(value), expiry)

    def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def clear(self) -> int:
        count = len(self._store)
        self._store.clear()
        return count

    def has(self, key: str) -> bool:
        return not self._expired(key)
