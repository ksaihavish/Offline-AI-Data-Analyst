"""A date x-axis must draw a line chart even when spacing is irregular.

Monthly/quarterly resample buckets vary in day count, so is_time is False —
but the result is still a timeseries and must not fall through to "no chart".
"""

from __future__ import annotations

import datetime

from backend.charts.builder import ChartBuilder
from backend.config.enums import ChartType, OperationType
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.models.result import ExecutionResult


def _monthly_result() -> ExecutionResult:
    data = [
        {"Order Date": datetime.date(2010, m, 1), "Units Sold": 1000 + m * 37}
        for m in range(1, 13)
    ]
    return ExecutionResult(
        data=data,
        columns=["Order Date", "Units Sold"],
        row_count=12,
        source_columns=["Order Date", "Units Sold"],
        operation="time_resample",
    )


def test_monthly_timeseries_produces_a_line_chart():
    plan = Plan(
        steps=[
            PlanStep(
                operation=OperationType.TIME_RESAMPLE,
                target_columns=[ColumnRef(name="Units Sold")],
                group_by=[ColumnRef(name="Order Date")],
                parameters={"interval": "1mo"},
            )
        ]
    )
    dash = ChartBuilder().build_dashboard(_monthly_result(), plan)

    assert dash.charts, "an irregular date axis must still produce a chart"
    assert dash.charts[0].chart_type == ChartType.LINE
    assert len(dash.charts[0].series[0].values) == 12
