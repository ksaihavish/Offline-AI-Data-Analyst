"""Distribution / describe operation.

Summarizes the spread of numeric columns — count, five-number summary, mean,
std, and IQR outlier count — as one row per column. Unlike outliers_iqr (which
FILTERS to the outlier rows and is empty when there are none), this always
returns an informative result, so "distribution of X" is answerable.
"""

from typing import Any

import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


def _f(value: Any) -> float | None:
    """Narrow a Polars scalar (broad static union) to float, preserving None."""
    return float(value) if value is not None else None


class DistributionOperation(BaseOperation):
    """One row per numeric target column describing its distribution."""

    def operation_type(self) -> OperationType:
        return OperationType.DISTRIBUTION

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df
        rows = []
        for ref in step.target_columns:
            name = ref.name
            if name not in df.columns:
                continue
            series = df[name].drop_nulls()
            if series.is_empty() or not series.dtype.is_numeric():
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            outliers = 0
            if q1 is not None and q3 is not None:
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outliers = int(((series < lower) | (series > upper)).sum())
            rows.append(
                {
                    "column": name,
                    "count": series.len(),
                    "min": _f(series.min()),
                    "q1": _f(q1),
                    "median": _f(series.median()),
                    "q3": _f(q3),
                    "max": _f(series.max()),
                    "mean": _f(series.mean()),
                    "std": _f(series.std()) or 0.0,
                    "outliers": outliers,
                }
            )
        return pl.DataFrame(rows) if rows else df.head(0)

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if not step.target_columns:
            errors.append("distribution requires target_columns")
        for ref in step.target_columns:
            if ref.name not in columns:
                errors.append(f"Column '{ref.name}' not found")
        return errors
