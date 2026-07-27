"""Abstract base class for the Executor stage."""

from abc import ABC, abstractmethod

import polars as pl

from backend.models.plan import Plan
from backend.models.result import ExecutionResult


class BaseExecutor(ABC):
    """Contract for executing a validated Plan against data."""

    @abstractmethod
    def execute(self, plan: Plan, df: pl.DataFrame) -> ExecutionResult:
        """Execute the plan on the DataFrame and return deterministic results."""
        ...
