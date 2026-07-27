import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class FilterRowsOperation(BaseOperation):
    """Filters rows based on target criteria."""

    def operation_type(self) -> OperationType:
        return OperationType.FILTER_ROWS

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty() or not step.filters:
            return df

        exprs = []
        for col_name, criteria in step.filters.items():
            if col_name not in df.columns:
                continue

            if isinstance(criteria, dict):
                op = criteria.get("op", "eq").lower()
                val = criteria.get("val")

                # Apply appropriate filter
                if op == "eq":
                    exprs.append(pl.col(col_name) == val)
                elif op == "neq":
                    exprs.append(pl.col(col_name) != val)
                elif op == "gt":
                    exprs.append(pl.col(col_name) > val)
                elif op == "gte":
                    exprs.append(pl.col(col_name) >= val)
                elif op == "lt":
                    exprs.append(pl.col(col_name) < val)
                elif op == "lte":
                    exprs.append(pl.col(col_name) <= val)
                elif op == "contains":
                    exprs.append(pl.col(col_name).cast(pl.String).str.contains(str(val)))
                elif op == "starts_with":
                    exprs.append(pl.col(col_name).cast(pl.String).str.starts_with(str(val)))
            else:
                # Default to equality
                exprs.append(pl.col(col_name) == criteria)

        if exprs:
            # Combine all filters with AND
            final_expr = exprs[0]
            for expr in exprs[1:]:
                final_expr = final_expr & expr
            return df.filter(final_expr)

        return df

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        for col in step.filters:
            if col not in columns:
                errors.append(f"Filter column '{col}' not found")
        return errors
