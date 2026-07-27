"""Disk-backed cache implementation over diskcache.

Used in the running application so cached turns survive a restart. Offline
and local — no network dependency (Rule: fully offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import diskcache

from backend.config.constants import CACHE_SIZE_LIMIT_GB
from backend.interfaces.base_cache import BaseCache

_BYTES_PER_GB = 1024**3


class DiskBackedCache(BaseCache):
    """A persistent key-value cache backed by diskcache."""

    def __init__(self, directory: Path, size_limit_gb: int = CACHE_SIZE_LIMIT_GB) -> None:
        self._cache = diskcache.Cache(str(directory), size_limit=size_limit_gb * _BYTES_PER_GB)

    def get(self, key: str) -> Any | None:
        return self._cache.get(key)

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        self._cache.set(key, value, expire=ttl)

    def delete(self, key: str) -> bool:
        return bool(self._cache.delete(key))

    def clear(self) -> int:
        return int(self._cache.clear())

    def has(self, key: str) -> bool:
        return bool(key in self._cache)
