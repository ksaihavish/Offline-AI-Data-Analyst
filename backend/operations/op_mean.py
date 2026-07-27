import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class MeanOperation(BaseOperation):
    """Calculates mean of specified columns."""

    def operation_type(self) -> OperationType:
        return OperationType.MEAN

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df
        for c in step.target_columns:
            if c.name not in df.columns:
                raise ValueError(f"Column '{c.name}' not found in DataFrame")
        target_cols = [c.name for c in step.target_columns]
        exprs = [pl.col(c).mean().alias(f"{c}_mean") for c in target_cols]
        return df.select(exprs)

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if not step.target_columns:
            errors.append("Mean operation requires target_columns")
        for col in step.target_columns:
            if col.name not in columns:
                errors.append(f"Column '{col.name}' not found")
        return errors
