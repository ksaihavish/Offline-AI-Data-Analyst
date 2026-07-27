"""Test determinism: same data + same plan = identical output (Rule 7).

Identical must hold across processes too, not merely within one: the cache
keys a turn by the hash of its plan and result, so any per-process ordering
turns every repeat of a question into a miss.
"""

import os
import subprocess
import sys
import textwrap

from backend.config.enums import OperationType
from backend.executor.executor import PlanExecutor
from backend.models.plan import ColumnRef, Plan, PlanStep


def test_same_plan_same_data_produces_identical_output(sample_plan, sample_df):
    """Executing the same plan on the same data twice must produce identical results."""
    executor = PlanExecutor()

    result_1 = executor.execute(sample_plan, sample_df)
    result_2 = executor.execute(sample_plan, sample_df)

    assert result_1 == result_2
    assert result_1.model_dump_json() == result_2.model_dump_json()


def test_determinism_is_independent_of_executor_instance(sample_plan, sample_df):
    """A fresh Executor must not change the answer."""
    assert (
        PlanExecutor().execute(sample_plan, sample_df).model_dump_json()
        == PlanExecutor().execute(sample_plan, sample_df).model_dump_json()
    )


def test_source_columns_ordering_is_stable(sample_df):
    """source_columns must have a defined order, not a set's iteration order.

    Python randomises str hashing per process, so a set-derived list reorders
    itself on every run — making the serialized result, and any hash taken of
    it, unstable across processes.
    """
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.GROUP_AGG,
                target_columns=[ColumnRef(name="revenue")],
                group_by=[ColumnRef(name="region")],
                parameters={"aggregations": [{"column": "revenue", "agg": "sum"}]},
                description="Sum revenue by region",
            )
        ]
    )
    result = PlanExecutor().execute(plan, sample_df)

    assert result.source_columns == sorted(result.source_columns)


_CROSS_PROCESS_SNIPPET = textwrap.dedent(
    """
    import random
    from datetime import date, timedelta

    import polars as pl

    from backend.config.enums import OperationType
    from backend.executor.executor import PlanExecutor
    from backend.models.plan import ColumnRef, Plan, PlanStep

    rng = random.Random(1729)
    regions = ["North", "South", "East", "West"]
    rows = []
    start = date(2023, 1, 1)
    for i in range(200):
        units = rng.randint(1, 500)
        revenue = round(units * rng.uniform(20.0, 100.0), 2)
        rows.append({
            "date": start + timedelta(days=i),
            "region": regions[i % len(regions)],
            "units": units,
            "revenue": revenue,
            "cost": round(revenue * rng.uniform(0.4, 0.8), 2),
        })
    df = pl.DataFrame(rows)

    plan = Plan(steps=[PlanStep(
        operation=OperationType.GROUP_AGG,
        target_columns=[ColumnRef(name="revenue")],
        group_by=[ColumnRef(name="region")],
        parameters={"aggregations": [{"column": "revenue", "agg": "sum"}]},
        description="Sum revenue by region",
    )])

    print(PlanExecutor().execute(plan, df).model_dump_json())
    """
)


def _run_with_hash_seed(seed: str) -> str:
    """Execute the same plan in a fresh interpreter with a given hash seed."""
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    proc = subprocess.run(
        [sys.executable, "-c", _CROSS_PROCESS_SNIPPET],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def test_determinism_across_processes():
    """Rule 7 must survive a change of process, not just of call site."""
    assert _run_with_hash_seed("0") == _run_with_hash_seed("1")
