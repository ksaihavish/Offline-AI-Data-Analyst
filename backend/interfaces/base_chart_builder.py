"""Abstract base class for the ChartBuilder stage."""

from abc import ABC, abstractmethod

from backend.models.chart import ChartSpec
from backend.models.plan import Plan
from backend.models.result import ExecutionResult
from backend.models.shape import ShapeProfile


class BaseChartBuilder(ABC):
    """Contract for building ChartSpec objects from execution results."""

    @abstractmethod
    def build(self, result: ExecutionResult, plan: Plan) -> list[ChartSpec]:
        """Build chart specifications from the execution result."""
        ...

    @abstractmethod
    def compute_shape(self, result: ExecutionResult) -> ShapeProfile:
        """Compute a ShapeProfile from the execution result data."""
        ...
