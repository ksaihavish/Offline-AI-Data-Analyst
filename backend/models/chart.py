"""Chart specification models.

ChartSpec is renderer-agnostic — it contains the data, not drawing instructions.
DashboardSpec groups multiple ChartSpecs with KPIs and a summary.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.config.enums import ChartType


class AxisSpec(BaseModel):
    """Specification for a chart axis."""

    label: str = ""
    column: str = ""
    dtype: str = "string"


class SeriesSpec(BaseModel):
    """A data series within a chart, with embedded computed values."""

    name: str
    column: str
    values: list[float | int | str | None] = Field(default_factory=list)
    color: str | None = None


class AnnotationSpec(BaseModel):
    """An annotation on a chart (e.g., outlier marker, threshold line)."""

    label: str
    annotation_type: str = "marker"  # marker, line, region
    value: float | str | None = None
    axis: str = "y"


class ChartOverride(BaseModel):
    """Metadata recorded when the rule table overrides a user/LLM chart preference."""

    requested: str
    selected: str
    rule: str
    shape_evidence: dict[str, Any] = Field(default_factory=dict)


class ChartSpec(BaseModel):
    """Renderer-agnostic chart specification with embedded computed values."""

    chart_type: ChartType
    title: str = ""
    x_axis: AxisSpec = Field(default_factory=AxisSpec)
    y_axis: AxisSpec = Field(default_factory=AxisSpec)
    series: list[SeriesSpec] = Field(default_factory=list)
    data_rows: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Pre-computed data rows for the chart",
    )
    annotations: list[AnnotationSpec] = Field(default_factory=list)
    source_columns: list[str] = Field(default_factory=list)
    chart_id: str = ""
    override: ChartOverride | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class KPISpec(BaseModel):
    """A single KPI value for a dashboard strip."""

    label: str
    value: float | int | str
    unit: str = ""
    change: float | None = None
    change_label: str = ""


class DashboardSpec(BaseModel):
    """A collection of charts + KPI strip + summary slot."""

    charts: list[ChartSpec] = Field(default_factory=list)
    kpis: list[KPISpec] = Field(default_factory=list)
    summary: str = ""
    title: str = ""
