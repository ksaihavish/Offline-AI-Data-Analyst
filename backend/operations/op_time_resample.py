import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class TimeResampleOperation(BaseOperation):
    """Resamples timeseries data into intervals."""

    def operation_type(self) -> OperationType:
        return OperationType.TIME_RESAMPLE

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df

        time_cols = [c.name for c in step.group_by if c.name in df.columns]
        if not time_cols:
            return df
        time_col = time_cols[0]

        interval = step.parameters.get("interval", "1mo")
        target_cols = [c.name for c in step.target_columns if c.name in df.columns]
        agg_type = step.parameters.get("aggregation", "mean").lower()

        # Ensure the date column is sorted
        sorted_df = df.sort(time_col)

        # Mapping aggregation
        agg_map = {
            "sum": lambda c: pl.col(c).sum(),
            "mean": lambda c: pl.col(c).mean(),
            "avg": lambda c: pl.col(c).mean(),
            "median": lambda c: pl.col(c).median(),
            "count": lambda c: pl.col(c).count(),
            "min": lambda c: pl.col(c).min(),
            "max": lambda c: pl.col(c).max(),
        }

        exprs = []
        for c in target_cols:
            if agg_type in agg_map:
                exprs.append(agg_map[agg_type](c))

        if not exprs:
            exprs.append(pl.len().alias("count"))

        return sorted_df.group_by_dynamic(time_col, every=interval).agg(exprs)

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if not step.group_by:
            errors.append("time_resample requires a time column in group_by")
        return errors
