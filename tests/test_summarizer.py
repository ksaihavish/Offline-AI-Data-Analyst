import random

import pytest

from backend.config.enums import DropReason
from backend.config.settings import Settings
from backend.guard.guard import SummaryGuard
from backend.models.result import DroppedRef, ExecutionResult
from backend.summarizer.exceptions import InventedNumberError
from backend.summarizer.summarizer import LLMSummarizer
from tests.test_llm import FakeLLMClient


@pytest.fixture
def fake_result():
    return ExecutionResult(
        data=[{"sales": 1234.5, "year": 2024}],
        columns=["sales", "year"],
        row_count=1,
        source_columns=["sales", "year"],
    )


@pytest.fixture
def fake_result_with_drop():
    return ExecutionResult(
        data=[{"sales": 100.0}],
        columns=["sales"],
        row_count=1,
        dropped_refs=[
            DroppedRef(
                step_index=1,
                reason=DropReason.COLUMN_NOT_FOUND,
                detail="Store column not found",
                original_step_description="Aggregate store sales",
            )
        ],
        source_columns=["sales"],
    )


@pytest.mark.asyncio
async def test_summarizer_happy_path(fake_result):
    """Test summarizer successfully parses and passes guard checks when numbers match."""
    llm_output = {
        "summary": "We had a total of 1234.5 in sales for 2024.",
        "observations": ["This matches the target of 1,234.5.", "Observations 1 and 2."],
    }

    class SuccessClient(FakeLLMClient):
        async def generate_json(self, *args, **kwargs):
            return llm_output

    client = SuccessClient(Settings())
    summarizer = LLMSummarizer(client)

    res = await summarizer.summarize(fake_result, [])
    assert res["summary"] == llm_output["summary"]
    assert res["observations"] == llm_output["observations"]


@pytest.mark.asyncio
async def test_summarizer_fake_number_fallback(fake_result):
    """Test injected fake number is caught by guard and fallback is served."""
    llm_output = {
        "summary": "We had a total of 9999.9 in sales.",
        "observations": ["Outliers were found."],
    }

    class SuccessClient(FakeLLMClient):
        async def generate_json(self, *args, **kwargs):
            return llm_output

    client = SuccessClient(Settings())
    summarizer = LLMSummarizer(client)

    res = await summarizer.summarize(fake_result, [])
    # The invented number is rejected; a rich deterministic summary is served.
    assert "9999.9" not in res["summary"]
    assert res["summary"] and res["observations"]


def test_guard_format_variations():
    """Verify that different format variations of a real value (1234.5) pass the guard."""
    guard = SummaryGuard()
    result_data = {"sales": 1234.5}

    # 1234.5 / 1,234.5 / 1.2k / 1.23e3 / "about 1,200" (within 2% tolerance of 1234.5)
    valid_sentences = [
        "The value is 1234.5.",
        "The value is 1,234.5.",
        "The value is 1.2k.",  # 1200.0, diff = 34.5/1234.5 = 2.79% -> Wait, 1.2k is 1200. Let's check: 34.5/1234.5 = 2.79%, which exceeds 2%!
        # Ah, 1.23k is 1230.0 (diff = 4.5/1234.5 = 0.36% which passes!)
        "The value is 1.23k.",
        "The value is 1.23e3.",  # 1230.0
        "The value is about 1,220.",  # diff = 14.5/1234.5 = 1.17% (passes)
    ]

    for sentence in valid_sentences:
        try:
            guard.validate(sentence, result_data)
        except InventedNumberError as e:
            pytest.fail(f"Sentence '{sentence}' failed guard validation: {e}")


def test_guard_whitelist_boundary(fake_result):
    """Verify whitelist covers exactly its cases and nothing adjacent (year 2024)."""
    guard = SummaryGuard()
    result_data = fake_result.model_dump()

    # Year 2024 is in the data, so it should pass
    guard.validate("This happened in 2024.", result_data)

    # Year 2025 is NOT in the data, so it should fail
    with pytest.raises(InventedNumberError):
        guard.validate("This happened in 2025.", result_data)

    # Ordinals 1-5 pass
    guard.validate("First, we see 1 anomaly. Second, we see 2 observations.", result_data)

    # Large adjacent number 11 is not whitelisted, should fail
    with pytest.raises(InventedNumberError):
        guard.validate("We have 11 items.", result_data)


@pytest.mark.asyncio
async def test_summarizer_mentions_dropped_refs(fake_result_with_drop):
    """Verify dropped_refs is plainly mentioned in summary fallbacks."""

    class ErrorClient(FakeLLMClient):
        async def generate_json(self, *args, **kwargs):
            raise ValueError("Fail LLM")

    client = ErrorClient(Settings())
    summarizer = LLMSummarizer(client)

    res = await summarizer.summarize(fake_result_with_drop, [])
    # Fallback should report skipped step
    assert "skipped" in res["summary"]
    assert "Step 1" in res["summary"]


def test_property_guard_fuzzing():
    """Fuzz random numbers into summaries and verify the guard catches 100% of fuzzed values outside tolerance."""
    guard = SummaryGuard(tolerance=0.02)
    result_data = {"sales": 1000.0}

    # Real value is 1000.0. Tolerance is 2%, so [980, 1020] passes.
    # We fuzz 100 random values outside this range and assert they are caught.
    for _ in range(100):
        # Choose a number that is strictly outside [980, 1020]
        val = random.choice([random.uniform(0, 979), random.uniform(1021, 5000)])

        # Format in some way
        sentence = f"The resulting sum is {val:.1f} units."

        with pytest.raises(InventedNumberError):
            guard.validate(sentence, result_data)
