import math

import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


def student_t_cdf(t: float, df: int) -> float:
    if df <= 0:
        return 0.5
    # Wallace approximation to standard normal
    # z = t * (1 - 1/(4*df)) / sqrt(1 + t^2/(2*df))
    z = t * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + (t**2) / (2.0 * df))
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


class CorrelationOperation(BaseOperation):
    """Calculates Pearson correlation (r) and p-value between two columns."""

    def operation_type(self) -> OperationType:
        return OperationType.CORRELATION

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty() or len(df) < 2:
            return pl.DataFrame({"r": [None], "p_value": [None]})

        target_cols = [c.name for c in step.target_columns if c.name in df.columns]
        if len(target_cols) < 2:
            return pl.DataFrame({"r": [None], "p_value": [None]})

        c1, c2 = target_cols[0], target_cols[1]

        # Calculate r using Polars
        corr_val = df.select(pl.corr(c1, c2)).item()

        if corr_val is None or math.isnan(corr_val):
            return pl.DataFrame({"r": [None], "p_value": [None]})

        unique_cols = list(set([c1, c2]))
        n = len(df.select([pl.col(c) for c in unique_cols]).drop_nulls())
        if n < 3:
            return pl.DataFrame({"r": [corr_val], "p_value": [None]})

        # Calculate t-statistic
        # t = r * sqrt((n-2)/(1 - r^2))
        try:
            r2 = corr_val**2
            if r2 >= 1.0:
                p_val = 0.0
            else:
                t = corr_val * math.sqrt((n - 2) / (1.0 - r2))
                # Two-tailed p-value
                p_val = 2.0 * (1.0 - student_t_cdf(abs(t), n - 2))
                p_val = max(0.0, min(1.0, p_val))
        except ZeroDivisionError:
            p_val = 0.0

        return pl.DataFrame({"r": [corr_val], "p_value": [p_val]})

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        if len(step.target_columns) < 2:
            errors.append("Correlation operation requires at least 2 target_columns")
        return errors
