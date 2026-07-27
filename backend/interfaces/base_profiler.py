"""Abstract base class for dataset profiling."""

from abc import ABC, abstractmethod

import polars as pl

from backend.models.profile import ColumnProfile, DatasetProfile


class BaseProfiler(ABC):
    """Contract for building a statistical profile of a dataset."""

    @abstractmethod
    def profile(self, dataset_id: str, df: pl.DataFrame) -> DatasetProfile:
        """Compute a full statistical profile of the given DataFrame."""
        ...

    @abstractmethod
    def profile_column(self, df: pl.DataFrame, column: str) -> ColumnProfile:
        """Compute a statistical profile of a single column."""
        ...
