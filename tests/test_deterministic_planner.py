"""Tests for the rules-based DeterministicPlanner fast path.

Each pattern family should parse to the right operation; ambiguous or
compositional requests must return None so the LLM planner takes over.
"""

from __future__ import annotations

import pytest

from backend.config.enums import OperationType
from backend.models.profile import ColumnProfile, DatasetProfile, DType
from backend.planner.deterministic import DeterministicPlanner


@pytest.fixture
def profile() -> DatasetProfile:
    def col(name: str, dtype: DType) -> ColumnProfile:
        return ColumnProfile(
            name=name, dtype=dtype, null_count=0, null_ratio=0.0,
            unique_count=10, cardinality_ratio=0.1,
        )

    return DatasetProfile(
        dataset_id="d",
        row_count=100,
        column_count=6,
        columns={
            "date": col("date", DType.DATE),
            "region": col("region", DType.CATEGORICAL),
            "product": col("product", DType.CATEGORICAL),
            "units": col("units", DType.NUMERIC),
            "revenue": col("revenue", DType.NUMERIC),
            "order id": col("order id", DType.IDENTIFIER),
        },
    )


@pytest.fixture
def planner() -> DeterministicPlanner:
    return DeterministicPlanner()


def _step(plan, i=0):
    assert plan is not None
    return plan.steps[i]


def test_grouped_average(planner, profile):
    step = _step(planner.parse("average revenue by region", profile))
    assert step.operation == OperationType.GROUP_AGG
    assert step.target_columns[0].name == "revenue"
    assert step.group_by[0].name == "region"
    assert step.parameters["aggregations"][0]["agg"] == "mean"


def test_grouped_sum_wording(planner, profile):
    step = _step(planner.parse("total revenue by product", profile))
    assert step.operation == OperationType.GROUP_AGG
    assert step.parameters["aggregations"][0]["agg"] == "sum"


def test_single_aggregate(planner, profile):
    step = _step(planner.parse("what is the total revenue?", profile))
    assert step.operation == OperationType.SUM
    assert step.target_columns[0].name == "revenue"


def test_count_by(planner, profile):
    step = _step(planner.parse("count of records by region", profile))
    assert step.operation == OperationType.GROUP_AGG
    assert step.parameters["aggregations"][0]["agg"] == "count"


def test_top_n_grouped(planner, profile):
    plan = planner.parse("top 5 products by revenue", profile)
    assert plan is not None
    assert plan.steps[0].operation == OperationType.GROUP_AGG
    assert plan.steps[1].operation == OperationType.TOP_N
    assert plan.steps[1].parameters["n"] == 5


def test_correlation(planner, profile):
    step = _step(planner.parse("correlation between units and revenue", profile))
    assert step.operation == OperationType.CORRELATION
    names = {c.name for c in step.target_columns}
    assert names == {"units", "revenue"}


def test_distribution_and_outliers(planner, profile):
    for q in ("distribution and outliers of revenue", "show outliers in revenue"):
        step = _step(planner.parse(q, profile))
        assert step.operation == OperationType.DISTRIBUTION
        assert step.target_columns[0].name == "revenue"


def test_over_time(planner, profile):
    step = _step(planner.parse("revenue over time", profile))
    assert step.operation == OperationType.TIME_RESAMPLE
    assert step.group_by[0].name == "date"


def test_by_month_uses_resample(planner, profile):
    step = _step(planner.parse("revenue by month", profile))
    assert step.operation == OperationType.TIME_RESAMPLE
    assert step.parameters["interval"] == "1mo"


def test_averaging_identifier_defers_to_llm(planner, profile):
    # 'order id' is an identifier, not a measure -> no confident plan.
    assert planner.parse("average order id by region", profile) is None


def test_column_names_with_agg_words_are_not_compositional():
    """A column named 'Total Revenue' must not be mistaken for a compositional
    'X and Y' request — this bug silently bailed on the most common measures."""

    def col(name, dtype):
        return ColumnProfile(
            name=name, dtype=dtype, null_count=0, null_ratio=0.0,
            unique_count=10, cardinality_ratio=0.1,
        )

    prof = DatasetProfile(
        dataset_id="d", row_count=100, column_count=3,
        columns={
            "Region": col("Region", DType.CATEGORICAL),
            "Total Revenue": col("Total Revenue", DType.NUMERIC),
            "Total Profit": col("Total Profit", DType.NUMERIC),
        },
    )
    step = _step(DeterministicPlanner().parse("average total revenue by region", prof))
    assert step.operation == OperationType.GROUP_AGG
    assert step.target_columns[0].name == "Total Revenue"
    assert step.group_by[0].name == "Region"


def test_compositional_defers_to_llm(planner, profile):
    # Two aggregations joined by "and" -> leave it to the LLM.
    assert planner.parse("mean units and total revenue", profile) is None


def test_semantic_column_matching():
    """User vocabulary maps to columns via synonyms and fuzzy matching."""

    def col(name, dtype):
        return ColumnProfile(
            name=name, dtype=dtype, null_count=0, null_ratio=0.0,
            unique_count=10, cardinality_ratio=0.1,
        )

    prof = DatasetProfile(
        dataset_id="d", row_count=100, column_count=3,
        columns={
            "Region": col("Region", DType.CATEGORICAL),
            "Total Revenue": col("Total Revenue", DType.NUMERIC),
            "Total Profit": col("Total Profit", DType.NUMERIC),
        },
    )
    p = DeterministicPlanner()

    # synonym: sales/turnover -> revenue, margin -> profit
    assert _step(p.parse("average sales by region", prof)).target_columns[0].name == "Total Revenue"
    assert _step(p.parse("margin by region", prof)).target_columns[0].name == "Total Profit"
    # fuzzy: a typo still resolves
    assert _step(p.parse("total revenoo by region", prof)).target_columns[0].name == "Total Revenue"


def test_unresolvable_defers_to_llm(planner, profile):
    assert planner.parse("show me something interesting", profile) is None
    assert planner.parse("hello there", profile) is None
