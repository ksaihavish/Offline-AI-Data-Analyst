"""Shared test fixtures.

FakeLLMClient: implements BaseLLMClient, returns canned JSON per role,
counts every call. Makes call-budget testing possible and CI offline.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from typing import Any

import polars as pl
import pytest

from backend.config.enums import ChartType, DType, IntentClass, OperationType, TurnRole
from backend.interfaces.base_llm_client import BaseLLMClient
from backend.interfaces.base_repository import BaseRepository
from backend.models.conversation import Conversation, ConversationContext, Turn
from backend.models.plan import ColumnRef, Plan, PlanStep
from backend.models.profile import ColumnProfile, DatasetProfile
from backend.models.result import ExecutionResult

# ---------------------------------------------------------------------------
# FakeLLMClient
# ---------------------------------------------------------------------------

_CANNED_PLAN_RESPONSE: dict[str, Any] = {
    "steps": [
        {
            "operation": "group_agg",
            "target_columns": [{"name": "revenue"}],
            "group_by": [{"name": "region"}],
            "filters": {},
            "parameters": {"aggregations": [{"column": "revenue", "agg": "sum"}]},
            "description": "Sum revenue by region",
        }
    ],
    "chart_preference": "bar",
    "title": "Revenue by Region",
    "explanation": "User wants to compare revenue across regions.",
}

_CANNED_ROUTER_RESPONSE: dict[str, Any] = {
    "intent_class": "analysis",
    "plan": _CANNED_PLAN_RESPONSE,
    "resolved_turn_index": None,
}

# The Summarizer must never emit a number that is absent from the results —
# the Guard rejects it and the summary silently degrades to the fallback template.
_CANNED_SUMMARY_RESPONSE: dict[str, Any] = {
    "summary": "Revenue is broken down by region, based on the computed aggregation.",
    "observations": ["Revenue varies across the regions shown."],
}

_CANNED_REPLY_RESPONSE: str = (
    "The data shows revenue broken down by region. "
    "The results are based on the computed aggregation."
)


class FakeLLMClient(BaseLLMClient):
    """Test double for the LLM client.

    Returns canned responses and tracks call counts.
    """

    def __init__(self) -> None:
        self._call_count: int = 0
        self._plan_response: dict[str, Any] = _CANNED_PLAN_RESPONSE
        self._router_response: dict[str, Any] = _CANNED_ROUTER_RESPONSE
        self._summary_response: dict[str, Any] = _CANNED_SUMMARY_RESPONSE
        self._reply_response: str = _CANNED_REPLY_RESPONSE
        self.prompts_seen: list[str] = []

    def _role_of(self, prompt: str) -> str:
        """Identify which stage is calling, from the prompt preamble."""
        if "You are the Summarizer" in prompt:
            return "summarizer"
        if "You are the Router and Planner" in prompt:
            return "router"
        return "planner"

    async def generate(self, prompt: str, system: str | None = None) -> str:
        """Return a canned text response."""
        self._call_count += 1
        self.prompts_seen.append(prompt)
        return self._reply_response

    async def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        """Return a canned JSON response chosen by calling stage."""
        self._call_count += 1
        self.prompts_seen.append(prompt)
        role = self._role_of(prompt)
        if role == "summarizer":
            payload = self._summary_response
        elif role == "router":
            payload = self._router_response
        else:
            payload = self._plan_response
        return json.loads(json.dumps(payload))

    def get_call_count(self) -> int:
        """Return total calls made."""
        return self._call_count

    def reset_call_count(self) -> None:
        """Reset the call counter."""
        self._call_count = 0

    def set_plan_response(self, response: dict[str, Any]) -> None:
        """Override the canned plan response for a test."""
        self._plan_response = response

    def set_router_response(self, response: dict[str, Any]) -> None:
        """Override the canned router response for a test."""
        self._router_response = response

    def set_summary_response(self, response: dict[str, Any]) -> None:
        """Override the canned summarizer response for a test."""
        self._summary_response = response

    def set_reply_response(self, response: str) -> None:
        """Override the canned reply response for a test."""
        self._reply_response = response


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class FakeRepository(BaseRepository):
    """In-memory repository serving one preloaded DataFrame."""

    def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
        self._frames = frames

    def load(self, path: Any) -> list[str]:
        return list(self._frames)

    def get_columns(self, dataset_id: str) -> list[str]:
        return self._frames[dataset_id].columns

    def get_row_count(self, dataset_id: str) -> int:
        return len(self._frames[dataset_id])

    def get_dataframe(self, dataset_id: str) -> pl.DataFrame:
        if dataset_id not in self._frames:
            raise KeyError(f"Dataset {dataset_id} not loaded.")
        return self._frames[dataset_id].clone()

    def list_datasets(self) -> list[str]:
        return list(self._frames)


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    """Provide a fresh FakeLLMClient instance."""
    return FakeLLMClient()


@pytest.fixture
def fake_repository(sample_df: pl.DataFrame, sample_profile: DatasetProfile) -> FakeRepository:
    """A repository holding `sample_df` under the `sample_profile` dataset id."""
    return FakeRepository({sample_profile.dataset_id: sample_df})


@pytest.fixture
def sample_profile() -> DatasetProfile:
    """Provide a sample DatasetProfile for testing."""
    return DatasetProfile(
        dataset_id="test-001",
        row_count=200,
        column_count=6,
        file_name="sample_sales.csv",
        columns={
            "date": ColumnProfile(
                name="date",
                dtype=DType.DATE,
                null_count=0,
                null_ratio=0.0,
                unique_count=50,
                cardinality_ratio=0.25,
                min_date="2023-01-01",
                max_date="2024-12-31",
            ),
            "region": ColumnProfile(
                name="region",
                dtype=DType.CATEGORICAL,
                null_count=0,
                null_ratio=0.0,
                unique_count=4,
                cardinality_ratio=0.02,
                top_values=["North", "South", "East", "West"],
            ),
            "product": ColumnProfile(
                name="product",
                dtype=DType.CATEGORICAL,
                null_count=0,
                null_ratio=0.0,
                unique_count=5,
                cardinality_ratio=0.025,
                top_values=["Widget", "Gadget", "Gizmo", "Doohickey", "Thingamajig"],
            ),
            "units": ColumnProfile(
                name="units",
                dtype=DType.NUMERIC,
                null_count=0,
                null_ratio=0.0,
                unique_count=80,
                cardinality_ratio=0.4,
                min_value=1.0,
                max_value=500.0,
                mean=120.0,
                median=100.0,
                std=80.0,
            ),
            "revenue": ColumnProfile(
                name="revenue",
                dtype=DType.NUMERIC,
                null_count=0,
                null_ratio=0.0,
                unique_count=180,
                cardinality_ratio=0.9,
                min_value=10.0,
                max_value=50000.0,
                mean=5000.0,
                median=3500.0,
                std=4500.0,
            ),
            "cost": ColumnProfile(
                name="cost",
                dtype=DType.NUMERIC,
                null_count=0,
                null_ratio=0.0,
                unique_count=170,
                cardinality_ratio=0.85,
                min_value=5.0,
                max_value=40000.0,
                mean=3500.0,
                median=2500.0,
                std=3800.0,
            ),
        },
    )


@pytest.fixture
def sample_df() -> pl.DataFrame:
    """A real DataFrame whose columns match `sample_profile`.

    Seeded locally so the frame is byte-identical on every run (Rule 7).
    """
    rng = random.Random(1729)
    regions = ["North", "South", "East", "West"]
    products = ["Widget", "Gadget", "Gizmo", "Doohickey", "Thingamajig"]
    start = date(2023, 1, 1)

    rows = []
    for i in range(200):
        units = rng.randint(1, 500)
        revenue = round(units * rng.uniform(20.0, 100.0), 2)
        rows.append(
            {
                "date": start + timedelta(days=i),
                "region": regions[i % len(regions)],
                "product": products[i % len(products)],
                "units": units,
                "revenue": revenue,
                "cost": round(revenue * rng.uniform(0.4, 0.8), 2),
            }
        )
    return pl.DataFrame(rows)


@pytest.fixture
def timeseries_df() -> pl.DataFrame:
    """A regularly spaced timeseries — the shape that must select a LINE chart."""
    start = date(2024, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(30)],
            "revenue": [100.0 + i * 5.0 for i in range(30)],
        }
    )


@pytest.fixture
def sample_plan() -> Plan:
    """Provide a sample Plan for testing."""
    return Plan(
        steps=[
            PlanStep(
                operation=OperationType.GROUP_AGG,
                target_columns=[ColumnRef(name="revenue")],
                group_by=[ColumnRef(name="region")],
                parameters={"aggregations": [{"column": "revenue", "agg": "sum"}]},
                description="Sum revenue by region",
            )
        ],
        chart_preference=ChartType.BAR,
        title="Revenue by Region",
    )


@pytest.fixture
def sample_result() -> ExecutionResult:
    """Provide a sample ExecutionResult for testing."""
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
        aggregations_applied=["sum"],
    )


@pytest.fixture
def sample_conversation() -> Conversation:
    """Provide a sample Conversation for testing."""
    return Conversation(
        conversation_id="conv-001",
        dataset_id="test-001",
        turns=[
            Turn(
                role=TurnRole.USER,
                message="Compare revenue by region",
                intent_class=IntentClass.ANALYSIS,
            ),
        ],
    )


@pytest.fixture
def sample_context(
    sample_conversation: Conversation, sample_profile: DatasetProfile
) -> ConversationContext:
    """Provide a sample ConversationContext for testing."""
    return ConversationContext(
        conversation_id=sample_conversation.conversation_id,
        dataset_id=sample_conversation.dataset_id,
        recent_turns=sample_conversation.turns[-5:],
        dataset_columns=sample_profile.column_names(),
        dataset_summary=f"{sample_profile.row_count} rows, {sample_profile.column_count} columns",
    )
