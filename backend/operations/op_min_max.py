import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class MinMaxOperation(BaseOperation):
    """Calculates min and max of specified columns."""

    def operation_type(self) -> OperationType:
        return OperationType.MIN_MAX

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df
        target_cols = [c.name for c in step.target_columns if c.name in df.columns]
        if not target_cols:
            return df
        exprs = []
        for c in target_cols:
            exprs.append(pl.col(c).min().alias(f"{c}_min"))
            exprs.append(pl.col(c).max().alias(f"{c}_max"))
        return df.select(exprs)

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if not step.target_columns:
            errors.append("MinMax operation requires target_columns")
        for col in step.target_columns:
            if col.name not in columns:
                errors.append(f"Column '{col.name}' not found")
        return errors
