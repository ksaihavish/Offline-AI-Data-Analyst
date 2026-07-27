import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class OutliersIQROperation(BaseOperation):
    """Detects or filters outliers in numeric columns using the IQR method."""

    def operation_type(self) -> OperationType:
        return OperationType.OUTLIERS_IQR

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df

        target_cols = [c.name for c in step.target_columns if c.name in df.columns]
        if not target_cols:
            return df

        action = step.parameters.get("action", "remove").lower()  # "remove" or "show"

        final_expr = None
        for col_name in target_cols:
            col_data = df.select(pl.col(col_name)).drop_nulls()
            if col_data.is_empty():
                continue

            # Compute Q1 and Q3
            q1_val = col_data[col_name].quantile(0.25)
            q3_val = col_data[col_name].quantile(0.75)
            if q1_val is None or q3_val is None:
                continue
            q1 = float(q1_val)
            q3 = float(q3_val)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            # Build condition
            if action == "show":
                # Is outlier
                cond = (pl.col(col_name) < lower) | (pl.col(col_name) > upper)
            else:
                # Is not outlier (keep)
                cond = (pl.col(col_name) >= lower) & (pl.col(col_name) <= upper)

            if final_expr is None:
                final_expr = cond
            elif action == "show":
                final_expr = final_expr | cond  # Outlier in any column
            else:
                final_expr = final_expr & cond  # Inlier in all columns

        if final_expr is not None:
            return df.filter(final_expr)

        return df

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if not step.target_columns:
            errors.append("outliers_iqr requires target_columns")
        return errors
