"""Test that oversized results cannot escape the Executor or reach the LLM.

MAX_ROWS caps what is read in; nothing capped what came out. A plan ending in
a filter ("remove the outliers") hands back nearly the whole dataset, which
became a 271 MB API response and an 81M-token Summarizer prompt. Truncation
must be bounded, honest (Rule 8) and counted truthfully.
"""

import polars as pl
import pytest

from backend.config.constants import MAX_RESULT_ROWS, MAX_SUMMARY_SAMPLE_ROWS
from backend.config.enums import DropReason, OperationType
from backend.executor.executor import PlanExecutor
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.models.result import ExecutionResult
from backend.summarizer.summarizer import LLMSummarizer, build_summary_view


@pytest.fixture
def oversized_df() -> pl.DataFrame:
    """A frame comfortably larger than MAX_RESULT_ROWS."""
    n = MAX_RESULT_ROWS + 5_000
    return pl.DataFrame(
        {
            "revenue": [float(i % 977) for i in range(n)],
            "region": [["North", "South", "East", "West"][i % 4] for i in range(n)],
        }
    )


def _passthrough_filter_plan() -> Plan:
    """A filter that keeps every row — the shape of 'remove the outliers'."""
    return Plan(
        steps=[
            PlanStep(
                operation=OperationType.FILTER_ROWS,
                filters={"revenue": {"op": "gte", "val": 0}},
                description="Keep everything",
            )
        ]
    )


def test_result_data_is_capped(oversized_df):
    """ExecutionResult.data must never exceed MAX_RESULT_ROWS."""
    result = PlanExecutor().execute(_passthrough_filter_plan(), oversized_df)

    assert len(result.data) == MAX_RESULT_ROWS


def test_capped_result_reports_the_true_row_count(oversized_df):
    """Truncating the payload must not falsify the count.

    The user is entitled to be told how many rows matched, even when we
    decline to ship them all.
    """
    result = PlanExecutor().execute(_passthrough_filter_plan(), oversized_df)

    assert result.row_count == len(oversized_df)
    assert result.row_count > len(result.data)


def test_truncation_is_recorded_honestly(oversized_df):
    """Rule 8: a silent truncation is a lie; record it as a DroppedRef."""
    result = PlanExecutor().execute(_passthrough_filter_plan(), oversized_df)

    reasons = [d.reason for d in result.dropped_refs]
    assert DropReason.EXCEEDS_ROW_LIMIT in reasons


def test_small_result_is_untouched_and_unflagged(sample_df):
    """A normal aggregate result must not be truncated or flagged."""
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

    assert len(result.data) == result.row_count
    assert not any(d.reason == DropReason.EXCEEDS_ROW_LIMIT for d in result.dropped_refs)


def test_summary_view_samples_rows():
    """The Summarizer sees a bounded sample, never the whole result."""
    result = ExecutionResult(
        data=[{"revenue": float(i)} for i in range(10_000)],
        columns=["revenue"],
        row_count=10_000,
        source_columns=["revenue"],
    )
    view = build_summary_view(result)

    assert len(view["data"]) == MAX_SUMMARY_SAMPLE_ROWS
    assert view["row_count"] == 10_000


def test_summary_view_stays_within_a_sane_prompt_budget():
    """A million-row result must not produce a multi-megabyte prompt."""
    result = ExecutionResult(
        data=[
            {"revenue": float(i), "region": "North", "sku": f"SKU-{i:05d}"} for i in range(200_000)
        ],
        columns=["revenue", "region", "sku"],
        row_count=200_000,
        source_columns=["revenue", "region", "sku"],
    )
    rendered = str(build_summary_view(result))

    # Four chars per token is the usual rough estimate; 20k tokens leaves
    # ample room beside the prompt template and the chart specs.
    assert len(rendered) < 80_000


async def test_summarizer_handles_a_huge_result_without_blowing_the_prompt(fake_llm):
    """End to end: a huge result summarizes without shipping every row."""
    result = ExecutionResult(
        data=[{"revenue": float(i % 100), "region": "North"} for i in range(150_000)],
        columns=["revenue", "region"],
        row_count=150_000,
        source_columns=["revenue", "region"],
    )
    fake_llm.set_summary_response({"summary": "The result covers many rows.", "observations": []})

    summary = await LLMSummarizer(fake_llm).summarize(result, [])

    assert summary["summary"]
    biggest_prompt = max(len(p) for p in fake_llm.prompts_seen)
    assert biggest_prompt < 200_000
