"""Tests for the LLM Planner."""

import pytest

from backend.config.enums import DType, OperationType
from backend.config.settings import Settings
from backend.llm.exceptions import LLMParseError
from backend.models.conversation import ConversationContext
from backend.models.profile import ColumnProfile, DatasetProfile
from backend.planner.planner import LLMPlanner
from tests.test_llm import FakeLLMClient


@pytest.fixture
def fake_context():
    return ConversationContext(turn_id="test", messages=[])


@pytest.fixture
def fake_profile():
    return DatasetProfile(
        dataset_id="test",
        row_count=100,
        column_count=2,
        columns={
            "col_a": ColumnProfile(
                name="col_a",
                dtype=DType.NUMERIC,
                null_count=0,
                null_ratio=0.0,
                unique_count=10,
                cardinality_ratio=0.1,
            ),
            "col_b": ColumnProfile(
                name="col_b",
                dtype=DType.FREE_TEXT,
                null_count=0,
                null_ratio=0.0,
                unique_count=100,
                cardinality_ratio=1.0,
            ),
        },
    )


@pytest.mark.asyncio
async def test_planner_success(fake_context, fake_profile):
    """Test planner successfully parses a plan."""
    valid_json = {
        "steps": [
            {
                "operation": "pct_change",
                "target_columns": [{"name": "col_a"}],
                "description": "trend analysis",
            }
        ],
        "chart_preference": "line",
        "title": "Test Plan",
    }

    class SuccessClient(FakeLLMClient):
        async def generate_json(self, *args, **kwargs):
            return valid_json

    client = SuccessClient(Settings())
    planner = LLMPlanner(client)

    plan = await planner.create_plan("test", fake_context, fake_profile)
    assert len(plan.steps) == 1
    assert plan.steps[0].operation == OperationType.PCT_CHANGE
    assert plan.title == "Test Plan"


@pytest.mark.asyncio
async def test_planner_fallback_on_error(fake_context, fake_profile):
    """Test planner returns fallback on parse error, zero retries."""

    class ErrorClient(FakeLLMClient):
        async def generate_json(self, *args, **kwargs):
            self._call_count += 1
            raise LLMParseError("Bad JSON")

    client = ErrorClient(Settings())
    planner = LLMPlanner(client)

    plan = await planner.create_plan("test", fake_context, fake_profile)

    # Assert fallback
    assert len(plan.steps) == 1
    assert plan.steps[0].operation == OperationType.MEAN
    assert plan.steps[0].target_columns[0].name == "col_a"
    assert plan.title == "Fallback Analysis"

    # Assert no retries
    assert client.get_call_count() == 1
