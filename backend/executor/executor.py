"""Plan Executor implementation."""

import logging

import polars as pl

from backend.config.constants import MAX_RESULT_ROWS
from backend.config.enums import DropReason
from backend.interfaces.base_executor import BaseExecutor
from backend.models.plan import Plan
from backend.models.result import DroppedRef, ExecutionResult
from backend.operations.registry import get_operation

logger = logging.getLogger(__name__)


class PlanExecutor(BaseExecutor):
    """Walks a validated Plan step-by-step and executes operations on Polars DataFrames."""

    def execute(self, plan: Plan, df: pl.DataFrame) -> ExecutionResult:
        # Seed everything for determinism
        pl.set_random_seed(42)

        current_df = df
        last_successful_step_id = None
        last_successful_op = None
        source_cols = set()
        aggs_applied: list[str] = []

        dropped_steps = []

        for i, step in enumerate(plan.steps):
            try:
                op_impl = get_operation(step.operation)

                # Pure function: (frame, params) -> frame
                # Step N consumes Step N-1 output (current_df)
                result_df = op_impl.execute(step, current_df)

                # Execution successful
                current_df = result_df
                last_successful_step_id = i
                last_successful_op = step.operation.value

                # Record source columns
                for col in step.target_columns:
                    source_cols.add(col.name)
                for col in step.group_by:
                    source_cols.add(col.name)
                for filter_col in step.filters:
                    source_cols.add(filter_col)

                # Track aggregations
                if step.operation.value in (
                    "sum",
                    "mean",
                    "median",
                    "count",
                    "min_max",
                    "group_agg",
                ):
                    aggs_applied.append(str(step.operation.value))

            except Exception as e:
                logger.error("Step %d (%s) failed during execution: %s", i, step.operation.value, e)
                # Step failed: record and continue using the previous dataframe
                dropped_steps.append(
                    DroppedRef(
                        step_index=i,
                        reason=DropReason.EMPTY_RESULT,
                        detail=f"Execution failed: {e}",
                        original_step_description=step.description,
                    )
                )

        # Convert final polars dataframe to list of dicts
        # Ensure values are converted to standard types for JSON serialization
        if current_df.is_empty():
            data = []
            columns = []
            row_count = 0
            is_empty = True
        else:
            columns = current_df.columns
            row_count = len(current_df)
            is_empty = False

            # Cap the payload, not the count. A plan whose last step is a
            # filter leaves the whole dataset in hand; serializing all of it
            # would hand the API a 271 MB body and the Summarizer a prompt
            # far past any context window. The count below stays truthful.
            if row_count > MAX_RESULT_ROWS:
                dropped_steps.append(
                    DroppedRef(
                        step_index=last_successful_step_id or 0,
                        reason=DropReason.EXCEEDS_ROW_LIMIT,
                        detail=(
                            f"Result has {row_count} rows; only the first "
                            f"{MAX_RESULT_ROWS} are returned."
                        ),
                        original_step_description="Result truncated to the row limit",
                    )
                )
                data = current_df.head(MAX_RESULT_ROWS).to_dicts()
            else:
                # Standard to_dicts handles nulls as None.
                data = current_df.to_dicts()

        return ExecutionResult(
            data=data,
            columns=columns,
            row_count=row_count,
            dropped_refs=dropped_steps,
            # sorted, not list(): str hashing is randomised per process, so a
            # set-derived list reorders across runs and unsettles the cache key.
            source_columns=sorted(source_cols),
            aggregations_applied=aggs_applied,
            step_id=last_successful_step_id,
            operation=last_successful_op,
            is_empty=is_empty,
        )
