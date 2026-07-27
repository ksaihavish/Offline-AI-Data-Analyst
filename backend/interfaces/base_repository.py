"""Abstract base class for dataset storage and retrieval."""

from abc import ABC, abstractmethod
from pathlib import Path

import polars as pl


class BaseRepository(ABC):
    """Contract for dataset loading, listing, and metadata access."""

    @abstractmethod
    def load(self, path: Path) -> list[str]:
        """Load a file, register it, and return the dataset IDs."""
        ...

    @abstractmethod
    def get_columns(self, dataset_id: str) -> list[str]:
        """Return the column names for a loaded dataset."""
        ...

    @abstractmethod
    def get_row_count(self, dataset_id: str) -> int:
        """Return the number of rows in a loaded dataset."""
        ...

    @abstractmethod
    def get_dataframe(self, dataset_id: str) -> pl.DataFrame:
        """Return the Polars DataFrame for a loaded dataset."""
        ...

    @abstractmethod
    def list_datasets(self) -> list[str]:
        """Return IDs of all currently loaded datasets."""
        ...
