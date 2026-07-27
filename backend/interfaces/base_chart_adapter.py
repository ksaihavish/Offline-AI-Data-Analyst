"""Abstract base class for frontend chart adapters."""

from abc import ABC, abstractmethod
from typing import Any

from backend.models.chart import ChartSpec


class BaseChartAdapter(ABC):
    """Contract for converting ChartSpec to renderer-specific props."""

    @abstractmethod
    def adapt(self, spec: ChartSpec) -> dict[str, Any]:
        """Convert a ChartSpec into renderer-specific props (pure function)."""
        ...

    @abstractmethod
    def supported_chart_types(self) -> list[str]:
        """Return chart types this adapter supports."""
        ...
