"""The distribution operation returns a stats row (never empty like a filter)."""

from __future__ import annotations

import polars as pl

from backend.config.enums import OperationType
from backend.models.plan import ColumnRef, PlanStep
from backend.operations.op_distribution import DistributionOperation


def test_distribution_returns_five_number_summary():
    df = pl.DataFrame({"Units Sold": list(range(1, 101)), "Region": ["N", "S"] * 50})
    step = PlanStep(
        operation=OperationType.DISTRIBUTION, target_columns=[ColumnRef(name="Units Sold")]
    )
    out = DistributionOperation().execute(step, df)
    row = out.to_dicts()[0]

    assert row["column"] == "Units Sold"
    assert row["count"] == 100
    assert row["min"] == 1.0
    assert row["max"] == 100.0
    assert row["median"] == 50.5
    assert row["outliers"] == 0  # a uniform range has no IQR outliers


def test_distribution_counts_outliers():
    df = pl.DataFrame({"x": [10.0] * 50 + [1_000_000.0]})  # one extreme value
    step = PlanStep(operation=OperationType.DISTRIBUTION, target_columns=[ColumnRef(name="x")])
    row = DistributionOperation().execute(step, df).to_dicts()[0]
    assert row["outliers"] >= 1


def test_distribution_skips_non_numeric():
    df = pl.DataFrame({"city": ["NY", "LA", "SF"]})
    step = PlanStep(operation=OperationType.DISTRIBUTION, target_columns=[ColumnRef(name="city")])
    assert DistributionOperation().execute(step, df).is_empty()
