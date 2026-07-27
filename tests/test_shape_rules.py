"""Test that chart type selection is statistical (ShapeProfile-driven).

Rule 5: a ShapeProfile computed from the result data drives the rule table.
If the Plan expresses a chart preference and the shape disagrees, shape wins.
"""

from datetime import date, timedelta

from backend.charts.builder import ChartBuilder
from backend.config.enums import ChartType, DType, OperationType
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.models.result import ExecutionResult


def _plan(preference: ChartType | None) -> Plan:
    return Plan(
        steps=[
            PlanStep(
                operation=OperationType.GROUP_AGG,
                target_columns=[ColumnRef(name="revenue")],
                group_by=[ColumnRef(name="region")],
                description="Sum revenue by region",
            )
        ],
        chart_preference=preference,
    )


def _categorical_result() -> ExecutionResult:
    return ExecutionResult(
        data=[
            {"region": "North", "revenue": 125000.0},
            {"region": "South", "revenue": 98000.0},
            {"region": "East", "revenue": 110000.0},
            {"region": "West", "revenue": 87000.0},
        ],
        columns=["region", "revenue"],
        row_count=4,
        source_columns=["region", "revenue"],
    )


def _timeseries_result(n: int = 30) -> ExecutionResult:
    start = date(2024, 1, 1)
    rows = [{"date": start + timedelta(days=i), "revenue": 100.0 + i * 5.0} for i in range(n)]
    return ExecutionResult(
        data=rows,
        columns=["date", "revenue"],
        row_count=n,
        source_columns=["date", "revenue"],
    )


def test_shape_overrides_plan_preference():
    """When shape says 'bar' but plan says 'line', shape wins — and says so."""
    charts = ChartBuilder().build(_categorical_result(), _plan(ChartType.LINE))

    assert len(charts) == 1
    assert charts[0].chart_type == ChartType.BAR

    override = charts[0].override
    assert override is not None, "an overridden preference must be recorded"
    assert override.requested == ChartType.LINE.value
    assert override.selected == ChartType.BAR.value
    assert override.rule, "the override must name the rule that fired"


def test_no_override_recorded_when_shape_agrees():
    """A preference the shape agrees with is not an override."""
    charts = ChartBuilder().build(_categorical_result(), _plan(ChartType.BAR))

    assert charts[0].chart_type == ChartType.BAR
    assert charts[0].override is None


def test_time_axis_selects_line_chart():
    """A regularly spaced temporal axis defaults to a line chart."""
    builder = ChartBuilder()
    result = _timeseries_result()

    shape = builder.compute_shape(result)
    assert shape.x_dtype == DType.DATE
    assert shape.is_time is True

    charts = builder.build(result, _plan(None))
    assert len(charts) == 1
    assert charts[0].chart_type == ChartType.LINE


def test_time_axis_beats_explicit_donut_preference():
    """Shape wins over preference on the temporal path too."""
    charts = ChartBuilder().build(_timeseries_result(), _plan(ChartType.DONUT))

    assert charts[0].chart_type == ChartType.LINE
    assert charts[0].override is not None
    assert charts[0].override.selected == ChartType.LINE.value


def test_single_value_selects_no_chart():
    """A single scalar result must not produce a chart."""
    result = ExecutionResult(
        data=[{"revenue_mean": 5000.0}],
        columns=["revenue_mean"],
        row_count=1,
        source_columns=["revenue"],
    )
    assert ChartBuilder().build(result, _plan(ChartType.BAR)) == []


def test_empty_result_selects_no_chart():
    """An empty result must not produce a chart."""
    result = ExecutionResult(data=[], columns=[], row_count=0, is_empty=True)
    assert ChartBuilder().build(result, _plan(ChartType.BAR)) == []


def test_shares_of_whole_select_donut():
    """Few categories summing to 100 with no negatives selects a donut."""
    result = ExecutionResult(
        data=[
            {"region": "North", "share": 40.0},
            {"region": "South", "share": 30.0},
            {"region": "East", "share": 20.0},
            {"region": "West", "share": 10.0},
        ],
        columns=["region", "share"],
        row_count=4,
        source_columns=["region", "share"],
    )
    charts = ChartBuilder().build(result, _plan(None))

    assert charts[0].chart_type == ChartType.DONUT


def test_high_cardinality_truncates_to_top_n():
    """Above BAR_MAX categories the chart is a top-N bar slice, and says so."""
    from backend.config.constants import TOP_N_LIMIT

    result = ExecutionResult(
        data=[{"sku": f"SKU-{i:03d}", "revenue": float(i * 10)} for i in range(60)],
        columns=["sku", "revenue"],
        row_count=60,
        source_columns=["sku", "revenue"],
    )
    charts = ChartBuilder().build(result, _plan(None))

    assert charts[0].chart_type == ChartType.BAR
    assert len(charts[0].data_rows) == TOP_N_LIMIT
    assert charts[0].metadata.get("more_count") == 60 - TOP_N_LIMIT


def test_chart_values_come_from_the_result():
    """Rule 4: the spec carries computed values, never a drawing instruction."""
    result = _categorical_result()
    charts = ChartBuilder().build(result, _plan(None))

    charted = {row["region"]: row["revenue"] for row in charts[0].data_rows}
    expected = {row["region"]: row["revenue"] for row in result.data}
    assert charted == expected
