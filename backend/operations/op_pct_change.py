import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class PctChangeOperation(BaseOperation):
    """Computes percentage change of target columns."""

    def operation_type(self) -> OperationType:
        return OperationType.PCT_CHANGE

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df

        target_cols = [c.name for c in step.target_columns if c.name in df.columns]
        if not target_cols:
            return df

        # Optional sorting by date/time
        group_cols = [c.name for c in step.group_by if c.name in df.columns]
        if group_cols:
            df = df.sort(group_cols[0])

        exprs = []
        for c in df.columns:
            if c in target_cols:
                exprs.append(pl.col(c).pct_change().alias(f"{c}_pct_change"))
            else:
                exprs.append(pl.col(c))

        return df.select(exprs)

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if not step.target_columns:
            errors.append("pct_change requires target_columns")
        return errors
