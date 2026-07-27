import time

import polars as pl
import pytest

from backend.config.enums import OperationType
from backend.executor.executor import PlanExecutor
from backend.models.plan import ColumnRef, Plan, PlanStep


@pytest.fixture
def base_df():
    return pl.DataFrame({"x": [1, 2, 3, 4, 5], "y": [10.0, 20.0, 30.0, 40.0, 50.0]})


def test_executor_determinism(base_df):
    """Test that running the same plan/data 50 times yields byte-identical output."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.SUM,
                target_columns=[ColumnRef(name="x"), ColumnRef(name="y")],
            ),
        ]
    )

    executor = PlanExecutor()
    res1 = executor.execute(plan, base_df)

    for _ in range(50):
        res2 = executor.execute(plan, base_df)
        assert res1.model_dump_json() == res2.model_dump_json()


def test_executor_step_chaining(base_df):
    """Test that Step N consumes Step N-1's output."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.FILTER_ROWS,
                filters={"x": {"op": "gt", "val": 2}},  # keeps x=3,4,5
            ),
            PlanStep(
                operation=OperationType.SUM,
                target_columns=[ColumnRef(name="x")],  # sum of 3,4,5 = 12
            ),
        ]
    )

    executor = PlanExecutor()
    res = executor.execute(plan, base_df)
    assert res.data == [{"x_sum": 12}]


def test_executor_step_failure_resilience(base_df):
    """Test that a failed step does not abort the pipeline and partial results are returned."""
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.FILTER_ROWS,
                filters={"x": {"op": "gt", "val": 2}},  # keeps x=3,4,5
            ),
            PlanStep(
                operation=OperationType.SUM,
                target_columns=[ColumnRef(name="non_existent_column")],  # will fail
            ),
            PlanStep(
                operation=OperationType.MEAN,
                target_columns=[ColumnRef(name="y")],  # mean of 30,40,50 = 40.0
            ),
        ]
    )

    executor = PlanExecutor()
    res = executor.execute(plan, base_df)

    # Final executed successfully should be step 2 (index 2: MEAN)
    # The failed step (index 1: SUM) was dropped/skipped.
    # The third step succeeded, consuming the dataframe from step 0 (x=3,4,5).
    assert res.data == [{"y_mean": 40.0}]
    assert len(res.dropped_refs) == 1
    assert res.dropped_refs[0].step_index == 1
    assert "non_existent_column" in res.dropped_refs[0].detail


def test_executor_performance_1m_rows():
    """Test 1M rows plan completes under 10s."""
    # Generate 1M rows
    df = pl.DataFrame({"x": list(range(1_000_000)), "y": [1.5] * 1_000_000})

    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.FILTER_ROWS, filters={"x": {"op": "lt", "val": 500_000}}
            ),
            PlanStep(operation=OperationType.SUM, target_columns=[ColumnRef(name="y")]),
        ]
    )

    executor = PlanExecutor()

    start_time = time.time()
    res = executor.execute(plan, df)
    duration = time.time() - start_time

    assert duration < 10.0
    assert res.data == [{"y_sum": 750000.0}]
