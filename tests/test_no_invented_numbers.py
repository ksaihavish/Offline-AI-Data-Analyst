"""Test that the LLM never invents numbers (Rules 1 and 8).

Every number a user sees must trace back to the ExecutionResult. The Guard is
the last checkpoint: when a summary carries a number the results do not
support, that summary must not reach the user.
"""

import pytest

from backend.guard.guard import SummaryGuard
from backend.models.result import ExecutionResult
from backend.summarizer.exceptions import InventedNumberError
from backend.summarizer.summarizer import LLMSummarizer


def test_guard_accepts_numbers_present_in_results(sample_result):
    """A summary quoting real result values passes untouched."""
    text = "North led with 125,000 while West trailed at 87,000."
    SummaryGuard().validate(text, sample_result.model_dump())


def test_guard_rejects_invented_number(sample_result):
    """A number absent from the results is an orphan and must be rejected."""
    with pytest.raises(InventedNumberError):
        SummaryGuard().validate("Revenue totalled 999,999.", sample_result.model_dump())


def test_guard_rejects_plausible_arithmetic(sample_result):
    """The tell-tale hallucination: a total the LLM computed itself.

    420,000 is the true sum of the four regions, but the Executor never
    produced it, so no user may be shown it.
    """
    with pytest.raises(InventedNumberError):
        SummaryGuard().validate(
            "Total revenue across all regions was 420,000.",
            sample_result.model_dump(),
        )


def test_guard_rejects_invented_year(sample_result):
    """Years are only trustworthy when the data actually contains them."""
    with pytest.raises(InventedNumberError):
        SummaryGuard().validate("Revenue grew through 1998.", sample_result.model_dump())


async def test_reply_numbers_match_execution_result(fake_llm, sample_result):
    """Every number in a delivered summary must appear in the execution result."""
    fake_llm.set_summary_response(
        {
            "summary": "North reached 125,000 and East reached 110,000.",
            "observations": ["South recorded 98,000."],
        }
    )
    summary = await LLMSummarizer(fake_llm).summarize(sample_result, [])

    delivered = summary["summary"] + " " + " ".join(summary["observations"])
    # Re-validating the delivered text is the invariant itself: whatever the
    # user is shown must survive the Guard.
    SummaryGuard().validate(delivered, sample_result.model_dump())


async def test_guard_strips_invented_numbers(fake_llm, sample_result):
    """An invented number must never reach the user.

    The Summarizer degrades to the verified-results template rather than
    passing the hallucination through or crashing the turn (Rule 8).
    """
    fake_llm.set_summary_response(
        {
            "summary": "Revenue totalled 999,999 across 47 regions.",
            "observations": ["Growth hit 88.5% year over year."],
        }
    )
    summary = await LLMSummarizer(fake_llm).summarize(sample_result, [])

    delivered = summary["summary"] + " " + " ".join(summary["observations"])
    assert "999,999" not in delivered
    assert "88.5" not in delivered
    # The deterministic summary cites computed aggregates (mean, total), which
    # are verified figures the Guard whitelists via the summary view.
    from backend.summarizer.summarizer import build_summary_view

    SummaryGuard().validate(delivered, build_summary_view(sample_result))


async def test_summarizer_falls_back_without_crashing_on_empty_result(fake_llm):
    """An empty result still yields a summary, never an exception (Rule 8)."""
    empty = ExecutionResult(data=[], columns=[], row_count=0, is_empty=True)
    fake_llm.set_summary_response({"summary": "There were 12,345 rows.", "observations": []})

    summary = await LLMSummarizer(fake_llm).summarize(empty, [])

    assert "12,345" not in summary["summary"]
    assert summary["summary"]
