"""Dataset and column profile models.

Computed once when a dataset is loaded; used by Validator and Planner.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.config.enums import DType


class ColumnProfile(BaseModel):
    """Statistical profile of a single column."""

    name: str
    dtype: DType
    null_count: int = Field(ge=0)
    null_ratio: float = Field(ge=0.0, le=1.0)
    unique_count: int = Field(ge=0)
    cardinality_ratio: float = Field(ge=0.0, le=1.0)
    is_all_null: bool = False
    profile_error: bool = False
    sample_values: list[str] = Field(default_factory=list)

    min_value: float | None = None
    max_value: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    has_negatives: bool = False
    outlier_count: int = 0
    outlier_indices: list[int] = Field(default_factory=list)

    # Categorical-only stats
    top_values: list[str] = Field(default_factory=list)

    # Temporal-only stats
    min_date: str | None = None
    max_date: str | None = None
    is_monotonic_date: bool = False


class DatasetProfile(BaseModel):
    """Full statistical profile of a loaded dataset."""

    dataset_id: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    columns: dict[str, ColumnProfile] = Field(default_factory=dict)
    file_name: str = ""
    file_size_bytes: int = Field(default=0, ge=0)
    all_null_columns: list[str] = Field(default_factory=list)

    def column_names(self) -> list[str]:
        """Return all column names."""
        return list(self.columns.keys())

    def numeric_columns(self) -> list[str]:
        """Return names of numeric columns."""
        return [n for n, c in self.columns.items() if c.dtype == DType.NUMERIC]

    def categorical_columns(self) -> list[str]:
        """Return names of categorical columns."""
        return [n for n, c in self.columns.items() if c.dtype == DType.CATEGORICAL]

    def temporal_columns(self) -> list[str]:
        """Return names of temporal columns."""
        return [n for n, c in self.columns.items() if c.dtype == DType.DATE]

    def profile_json(self) -> str:
        """Token-compact serialization for the Planner prompt.
        HARD CAP ~1500 tokens. Drops large arrays to save space.
        """
        import json

        cols: dict[str, dict[str, Any]] = {}
        for name, col in self.columns.items():
            # Basic info
            col_info: dict[str, Any] = {
                "t": col.dtype.value,
                "u": col.unique_count,
            }
            if col.null_ratio > 0:
                col_info["nr"] = round(col.null_ratio, 3)

            if col.dtype == DType.NUMERIC:
                col_info["min"] = col.min_value
                col_info["max"] = col.max_value
                if col.outlier_count > 0:
                    col_info["outliers"] = col.outlier_count
            elif col.dtype == DType.CATEGORICAL:
                col_info["top"] = col.top_values[:5]
            elif col.dtype == DType.DATE:
                col_info["min"] = col.min_date
                col_info["max"] = col.max_date
                if col.is_monotonic_date:
                    col_info["mon"] = True

            cols[name] = col_info

        data = {
            "id": self.dataset_id,
            "rows": self.row_count,
            "cols": self.column_count,
            "columns": cols,
        }
        return json.dumps(data, separators=(",", ":"))
