"""Abstract base class for dataset format readers."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import polars as pl


class BaseReader(ABC):
    """Contract for a specific file format reader (e.g., CSV, Parquet)."""

    @abstractmethod
    def can_read(self, path: Path) -> bool:
        """Return True if this reader handles the given file extension."""
        ...

    @abstractmethod
    def read(self, path: Path, max_rows: int, **kwargs: Any) -> pl.DataFrame:
        """Read the file into a DataFrame, enforcing the MAX_ROWS limit."""
        ...

    def get_metadata(self, path: Path) -> dict[str, Any]:
        """Return format-specific metadata (e.g., sheet names for Excel)."""
        return {}
