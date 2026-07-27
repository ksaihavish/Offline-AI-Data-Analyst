"""Abstract base class for individual analytical operations."""

from abc import ABC, abstractmethod

import polars as pl

from backend.config.enums import OperationType
from backend.models.plan import PlanStep


class BaseOperation(ABC):
    """Contract for a single analytical operation (e.g., aggregate, filter)."""

    @abstractmethod
    def operation_type(self) -> OperationType:
        """Return the operation type this implementation handles."""
        ...

    @abstractmethod
    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        """Execute the operation defined by the PlanStep on the DataFrame."""
        ...

    @abstractmethod
    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        """Return a list of validation errors (empty if valid)."""
        ...
