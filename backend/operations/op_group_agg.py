import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class GroupAggOperation(BaseOperation):
    """Calculates grouped aggregations."""

    def operation_type(self) -> OperationType:
        return OperationType.GROUP_AGG

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df
        group_cols = [c.name for c in step.group_by if c.name in df.columns]
        if not group_cols:
            return df

        target_cols = [c.name for c in step.target_columns if c.name in df.columns]

        # Build aggregations from parameters
        aggs = step.parameters.get("aggregations", [])
        exprs = []

        # Mapping string aggs to polars
        agg_map = {
            "sum": lambda c: pl.col(c).sum().alias(f"{c}_sum"),
            "mean": lambda c: pl.col(c).mean().alias(f"{c}_mean"),
            "avg": lambda c: pl.col(c).mean().alias(f"{c}_mean"),
            "median": lambda c: pl.col(c).median().alias(f"{c}_median"),
            "count": lambda c: pl.col(c).count().alias(f"{c}_count"),
            "min": lambda c: pl.col(c).min().alias(f"{c}_min"),
            "max": lambda c: pl.col(c).max().alias(f"{c}_max"),
        }

        for item in aggs:
            c = item.get("column")
            op = item.get("agg", "sum").lower()
            if c in df.columns and op in agg_map:
                exprs.append(agg_map[op](c))

        # Fallback: if no aggregations specified in parameters, aggregate targets with mean
        if not exprs and target_cols:
            for c in target_cols:
                exprs.append(pl.col(c).mean().alias(f"{c}_mean"))

        # Fallback 2: if still no exprs, just count rows
        if not exprs:
            exprs.append(pl.len().alias("count"))

        # maintain_order is required, not cosmetic: Polars parallelises the
        # hash aggregation and returns groups in arbitrary order otherwise, so
        # the same plan on the same frame yields a different row order per run
        # (Rule 7). Sorting the keys afterwards makes the order total.
        grouped = df.group_by(group_cols, maintain_order=True).agg(exprs)
        return grouped.sort(group_cols)

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if not step.group_by:
            errors.append("group_agg operation requires group_by columns")
        for col in step.group_by:
            if col.name not in columns:
                errors.append(f"Group-by column '{col.name}' not found")
        for col in step.target_columns:
            if col.name not in columns:
                errors.append(f"Target column '{col.name}' not found")
        return errors
