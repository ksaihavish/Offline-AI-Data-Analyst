"""ShapeProfile — statistical shape of a result dataset.

Drives chart type selection (Rule 5).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from backend.config.enums import DType


class ShapeProfile(BaseModel):
    """Statistical shape descriptor of an execution result.

    Used to determine the best chart type.
    """

    n_rows: int = Field(default=0, ge=0)
    n_series: int = Field(default=0, ge=0)
    x_dtype: DType = DType.UNKNOWN
    y_dtype: DType = DType.UNKNOWN
    cardinality: int = Field(default=0, ge=0)
    has_negatives: dict[str, bool] = Field(default_factory=dict)
    sums_to_whole: bool = False
    is_time: bool = False
    outlier_count: dict[str, int] = Field(default_factory=dict)
    correlation_r: float | None = None
    correlation_p: float | None = None
    skewness: dict[str, float] = Field(default_factory=dict)
    dominance_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
