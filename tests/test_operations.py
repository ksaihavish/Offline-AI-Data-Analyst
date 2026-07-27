import polars as pl
import pytest

from backend.config.enums import OperationType
from backend.models.plan import ColumnRef, PlanStep
from backend.operations.op_correlation import CorrelationOperation
from backend.operations.op_count import CountOperation
from backend.operations.op_filter_rows import FilterRowsOperation
from backend.operations.op_group_agg import GroupAggOperation
from backend.operations.op_mean import MeanOperation
from backend.operations.op_median import MedianOperation
from backend.operations.op_min_max import MinMaxOperation
from backend.operations.op_outliers_iqr import OutliersIQROperation
from backend.operations.op_pct_change import PctChangeOperation
from backend.operations.op_sum import SumOperation
from backend.operations.op_time_resample import TimeResampleOperation
from backend.operations.op_top_n import TopNOperation


@pytest.fixture
def sample_df():
    return pl.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": ["x", "y", "x", "y", "x"],
            "c": [10.0, None, 30.0, 40.0, 50.0],
        }
    )


def test_op_sum(sample_df):
    op = SumOperation()
    step = PlanStep(
        operation=OperationType.SUM, target_columns=[ColumnRef(name="a"), ColumnRef(name="c")]
    )
    res = op.execute(step, sample_df)
    assert res.columns == ["a_sum", "c_sum"]
    assert len(res) == 1
    assert res["a_sum"][0] == 15.0
    assert res["c_sum"][0] == 130.0


def test_op_mean(sample_df):
    op = MeanOperation()
    step = PlanStep(
        operation=OperationType.MEAN, target_columns=[ColumnRef(name="a"), ColumnRef(name="c")]
    )
    res = op.execute(step, sample_df)
    assert res["a_mean"][0] == 3.0
    # Mean of 10, 30, 40, 50 = 130 / 4 = 32.5
    assert res["c_mean"][0] == 32.5


def test_op_median(sample_df):
    op = MedianOperation()
    step = PlanStep(
        operation=OperationType.MEDIAN, target_columns=[ColumnRef(name="a"), ColumnRef(name="c")]
    )
    res = op.execute(step, sample_df)
    assert res["a_median"][0] == 3.0
    # Median of 10, 30, 40, 50 is 35.0
    assert res["c_median"][0] == 35.0


def test_op_count(sample_df):
    op = CountOperation()
    step = PlanStep(
        operation=OperationType.COUNT, target_columns=[ColumnRef(name="a"), ColumnRef(name="c")]
    )
    res = op.execute(step, sample_df)
    assert res["a_count"][0] == 5
    assert res["c_count"][0] == 4


def test_op_min_max(sample_df):
    op = MinMaxOperation()
    step = PlanStep(operation=OperationType.MIN_MAX, target_columns=[ColumnRef(name="a")])
    res = op.execute(step, sample_df)
    assert res["a_min"][0] == 1.0
    assert res["a_max"][0] == 5.0


def test_op_group_agg(sample_df):
    op = GroupAggOperation()
    step = PlanStep(
        operation=OperationType.GROUP_AGG,
        group_by=[ColumnRef(name="b")],
        target_columns=[ColumnRef(name="a")],
        parameters={"aggregations": [{"column": "a", "agg": "sum"}]},
    )
    res = op.execute(step, sample_df)
    # Group by b: 'x' (1, 3, 5 -> sum=9), 'y' (2, 4 -> sum=6)
    x_sum = res.filter(pl.col("b") == "x")["a_sum"][0]
    y_sum = res.filter(pl.col("b") == "y")["a_sum"][0]
    assert x_sum == 9.0
    assert y_sum == 6.0


def test_op_filter_rows(sample_df):
    op = FilterRowsOperation()
    step = PlanStep(
        operation=OperationType.FILTER_ROWS, filters={"a": {"op": "gt", "val": 2.0}, "b": "x"}
    )
    res = op.execute(step, sample_df)
    # rows where a > 2 and b == 'x': a=3 (b='x'), a=5 (b='x')
    assert len(res) == 2
    assert res["a"].to_list() == [3.0, 5.0]


def test_op_top_n(sample_df):
    op = TopNOperation()
    step = PlanStep(
        operation=OperationType.TOP_N, parameters={"n": 2, "sort_by": "a", "descending": True}
    )
    res = op.execute(step, sample_df)
    assert len(res) == 2
    assert res["a"].to_list() == [5.0, 4.0]


def test_op_time_resample():
    df = pl.DataFrame(
        {
            "date": pl.date_range(
                start=pl.date(2023, 1, 1), end=pl.date(2023, 1, 10), interval="1d", eager=True
            ),
            "val": [1.0] * 10,
        }
    )
    op = TimeResampleOperation()
    step = PlanStep(
        operation=OperationType.TIME_RESAMPLE,
        group_by=[ColumnRef(name="date")],
        target_columns=[ColumnRef(name="val")],
        parameters={"interval": "5d", "aggregation": "sum"},
    )
    res = op.execute(step, df)
    # Resample 5 days
    assert len(res) == 3
    assert res["val"].to_list() == [2.0, 5.0, 3.0]


def test_op_pct_change(sample_df):
    op = PctChangeOperation()
    step = PlanStep(operation=OperationType.PCT_CHANGE, target_columns=[ColumnRef(name="a")])
    res = op.execute(step, sample_df)
    # pct change on [1, 2, 3, 4, 5] -> [null, 1.0, 0.5, 0.3333, 0.25]
    pcts = res["a_pct_change"].to_list()
    assert pcts[0] is None
    assert pytest.approx(pcts[1]) == 1.0
    assert pytest.approx(pcts[2]) == 0.5


def test_op_correlation(sample_df):
    op = CorrelationOperation()
    step = PlanStep(
        operation=OperationType.CORRELATION,
        target_columns=[ColumnRef(name="a"), ColumnRef(name="a")],
    )
    res = op.execute(step, sample_df)
    # Correlation of a column with itself is 1.0
    assert res["r"][0] == 1.0
    assert res["p_value"][0] == 0.0


def test_op_outliers_iqr():
    df = pl.DataFrame(
        {
            "val": [1.0, 1.1, 1.2, 1.0, 1.1, 10.0, 1.2, 1.0]  # 10.0 is outlier
        }
    )
    op = OutliersIQROperation()
    step = PlanStep(
        operation=OperationType.OUTLIERS_IQR,
        target_columns=[ColumnRef(name="val")],
        parameters={"action": "remove"},
    )
    res = op.execute(step, df)
    assert len(res) == 7
    assert 10.0 not in res["val"].to_list()

    # Show outliers only
    step_show = PlanStep(
        operation=OperationType.OUTLIERS_IQR,
        target_columns=[ColumnRef(name="val")],
        parameters={"action": "show"},
    )
    res_show = op.execute(step_show, df)
    assert len(res_show) == 1
    assert res_show["val"][0] == 10.0
