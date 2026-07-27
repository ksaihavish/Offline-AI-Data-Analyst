import polars as pl

from backend.config.enums import OperationType
from backend.interfaces.base_operation import BaseOperation
from backend.models.plan import PlanStep


class TopNOperation(BaseOperation):
    """Sorts dataframe and extracts top N records."""

    def operation_type(self) -> OperationType:
        return OperationType.TOP_N

    def execute(self, step: PlanStep, df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df

        n = int(step.parameters.get("n", 10))
        sort_by = step.parameters.get("sort_by")
        descending = bool(step.parameters.get("descending", True))

        if not sort_by:
            # Fallback to first column
            sort_by = df.columns[0]

        if sort_by not in df.columns:
            return df

        return df.sort(sort_by, descending=descending).head(n)

    def validate(self, step: PlanStep, columns: list[str]) -> list[str]:
        errors = []
        sort_by = step.parameters.get("sort_by")
        if sort_by and sort_by not in columns:
            errors.append(f"Sort column '{sort_by}' not found")
        return errors
