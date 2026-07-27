import random
from typing import Any

import pytest

from backend.charts.builder import ChartBuilder
from backend.config.enums import ChartType, DType
from backend.interfaces.base_chart_adapter import BaseChartAdapter
from backend.models.chart import ChartSpec
from backend.models.plan import Plan
from backend.models.result import ExecutionResult


class JSONDebugAdapter(BaseChartAdapter):
    """Trivial JSON-debug adapter to prove renderer-independence."""

    def adapt(self, spec: ChartSpec) -> dict[str, Any]:
        return {
            "type": spec.chart_type.value,
            "x": spec.x_axis.column,
            "y": spec.y_axis.column,
            "num_rows": len(spec.data_rows),
            "series_names": [s.name for s in spec.series],
        }

    def supported_chart_types(self) -> list[str]:
        return [t.value for t in ChartType]


@pytest.fixture
def builder():
    return ChartBuilder()


def test_rule_anomaly_detection(builder):
    """is_time and outlier_count > OUTLIER_MIN -> anomaly."""
    # OUTLIER_MIN is 0, so 1 outlier triggers it
    result = ExecutionResult(
        data=[
            {"date": "2023-01-01", "val": 1.0},
            {"date": "2023-01-02", "val": 1.1},
            {"date": "2023-01-03", "val": 10.0},  # outlier
            {"date": "2023-01-04", "val": 1.2},
            {"date": "2023-01-05", "val": 1.0},
        ],
        columns=["date", "val"],
        row_count=5,
        source_columns=["date", "val"],
    )
    plan = Plan(steps=[])

    charts = builder.build(result, plan)
    assert len(charts) == 1
    assert charts[0].chart_type == ChartType.ANOMALY
    assert len(charts[0].annotations) > 0  # Should have outlier bound annotations


def test_rule_line_chart(builder):
    """is_time and no outliers -> line."""
    result = ExecutionResult(
        data=[
            {"date": "2023-01-01", "val": 1.0},
            {"date": "2023-01-02", "val": 1.1},
            {"date": "2023-01-03", "val": 1.2},
            {"date": "2023-01-04", "val": 1.3},
        ],
        columns=["date", "val"],
        row_count=4,
        source_columns=["date", "val"],
    )
    plan = Plan(steps=[])

    charts = builder.build(result, plan)
    assert len(charts) == 1
    assert charts[0].chart_type == ChartType.LINE


def test_rule_scatter_strong_correlation(builder):
    """|r| >= R_MIN (0.5) and p <= P_MAX (0.05) -> scatter."""
    result = ExecutionResult(
        data=[
            {"x": 1.0, "y": 10.0},
            {"x": 2.0, "y": 20.0},
            {"x": 3.0, "y": 30.0},
            {"x": 4.0, "y": 40.0},
            {"x": 5.0, "y": 50.0},
        ],
        columns=["x", "y"],
        row_count=5,
        source_columns=["x", "y"],
    )
    plan = Plan(steps=[])

    charts = builder.build(result, plan)
    assert len(charts) == 1
    assert charts[0].chart_type == ChartType.SCATTER


def test_rule_no_scatter_weak_correlation(builder):
    """|r| < R_MIN -> table fallback (no chart)."""
    result = ExecutionResult(
        data=[
            {"x": 1.0, "y": 10.0},
            {"x": 2.0, "y": -15.0},
            {"x": 3.0, "y": 42.0},
            {"x": 4.0, "y": 0.0},
            {"x": 5.0, "y": 8.0},
        ],
        columns=["x", "y"],
        row_count=5,
        source_columns=["x", "y"],
    )
    plan = Plan(steps=[])

    charts = builder.build(result, plan)
    assert len(charts) == 0  # Table fallback


def test_rule_donut_chart(builder):
    """cardinality <= 6, sums_to_whole, no negatives -> donut."""
    result = ExecutionResult(
        data=[
            {"cat": "A", "val": 0.3},
            {"cat": "B", "val": 0.7},
        ],
        columns=["cat", "val"],
        row_count=2,
        source_columns=["cat", "val"],
    )
    plan = Plan(steps=[])

    charts = builder.build(result, plan)
    assert len(charts) == 1
    assert charts[0].chart_type == ChartType.DONUT


def test_donut_boundary_donut_vs_bar(builder):
    """cardinality <= 6 (donut) vs 7 (bar) boundary."""
    # 6 categories -> donut
    result_6 = ExecutionResult(
        data=[{"cat": f"C{i}", "val": 1.0 / 6.0} for i in range(6)],
        columns=["cat", "val"],
        row_count=6,
        source_columns=["cat", "val"],
    )
    charts_6 = builder.build(result_6, Plan())
    assert charts_6[0].chart_type == ChartType.DONUT

    # 7 categories -> bar
    result_7 = ExecutionResult(
        data=[{"cat": f"C{i}", "val": 1.0 / 7.0} for i in range(7)],
        columns=["cat", "val"],
        row_count=7,
        source_columns=["cat", "val"],
    )
    charts_7 = builder.build(result_7, Plan())
    assert charts_7[0].chart_type == ChartType.BAR


def test_donut_negatives_impossible(builder):
    """negatives present -> donut impossible, falls back to bar."""
    result = ExecutionResult(
        data=[
            {"cat": "A", "val": 1.2},
            {"cat": "B", "val": -0.2},  # negative!
        ],
        columns=["cat", "val"],
        row_count=2,
        source_columns=["cat", "val"],
    )
    # The sum is 1.0 (sums_to_whole), but negative exists
    charts = builder.build(result, Plan())
    assert charts[0].chart_type == ChartType.BAR


def test_rule_bar_top_n(builder):
    """cardinality > BAR_MAX (25) -> top_n(15) slice bar."""
    result = ExecutionResult(
        data=[{"cat": f"C{i}", "val": float(i)} for i in range(30)],
        columns=["cat", "val"],
        row_count=30,
        source_columns=["cat", "val"],
    )
    charts = builder.build(result, Plan())
    assert charts[0].chart_type == ChartType.BAR
    assert len(charts[0].data_rows) == 15
    assert charts[0].metadata["more_count"] == 15


def test_override_contradiction(builder):
    """override is recorded when user preference contradicts shape profile selection."""
    result = ExecutionResult(
        data=[
            {"cat": "A", "val": 0.3},
            {"cat": "B", "val": 0.7},
        ],
        columns=["cat", "val"],
        row_count=2,
        source_columns=["cat", "val"],
    )
    # Shape dictates Donut, user requested Line
    plan = Plan(steps=[], chart_preference=ChartType.LINE)

    charts = builder.build(result, plan)
    assert charts[0].chart_type == ChartType.DONUT
    assert charts[0].override is not None
    assert charts[0].override.requested == "line"
    assert charts[0].override.selected == "donut"


def test_data_drift_identity(builder):
    """ChartSpec.data exactly equals executor output (zero transformation drift)."""
    result = ExecutionResult(
        data=[
            {"cat": "A", "val": 10},
            {"cat": "B", "val": 20},
        ],
        columns=["cat", "val"],
        row_count=2,
        source_columns=["cat", "val"],
    )
    charts = builder.build(result, Plan())
    assert charts[0].data_rows == result.data


def test_adapter_purity():
    """Adapter same spec -> same props, 1000x."""
    spec = ChartSpec(
        chart_type=ChartType.BAR,
        title="Test Bar",
        x_axis={"column": "cat", "label": "Category", "dtype": "string"},
        y_axis={"column": "val", "label": "Value", "dtype": "numeric"},
        series=[{"name": "val", "column": "val", "values": [10, 20]}],
        data_rows=[{"cat": "A", "val": 10}, {"cat": "B", "val": 20}],
    )

    adapter = JSONDebugAdapter()
    props1 = adapter.adapt(spec)

    for _ in range(1000):
        props2 = adapter.adapt(spec)
        assert props1 == props2


def test_property_test_crashes(builder):
    """Generate 100 random ShapeProfile states, assert rule table never crashes."""
    dtypes = [DType.CATEGORICAL, DType.NUMERIC, DType.DATE]

    for _ in range(100):
        # We synthesize random execution results that match random shape profiles
        rows = random.randint(1, 100)
        card = random.randint(1, 50)

        # Build random df to pass to builder
        x_dt = random.choice(dtypes)
        y_dt = random.choice([DType.NUMERIC, DType.CATEGORICAL])

        data = []
        for i in range(rows):
            x_val = (
                f"X_{i % card}"
                if x_dt == DType.CATEGORICAL
                else (i if x_dt == DType.NUMERIC else f"2023-01-{i % 28 + 1:02d}")
            )
            y_val = (
                random.uniform(-50, 150) if y_dt == DType.NUMERIC else f"Y_{random.randint(1, 5)}"
            )
            data.append({"x": x_val, "y": y_val})

        result = ExecutionResult(
            data=data, columns=["x", "y"], row_count=rows, source_columns=["x", "y"]
        )

        try:
            # Should either succeed returning a spec, fallback or fail gracefully
            builder.build(result, Plan())
        except Exception as e:
            pytest.fail(f"Selection crashed on random shape: {e}")
