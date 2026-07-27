from typing import Any

import pytest

from backend.charts.builder import ChartBuilder
from backend.config.enums import IntentClass, OperationType, TurnRole
from backend.config.settings import Settings
from backend.conversation.service import ConversationService, build_context_window
from backend.executor.executor import PlanExecutor
from backend.interfaces.base_repository import BaseRepository
from backend.llm.exceptions import LLMError
from backend.models.conversation import Conversation, Turn
from backend.models.profile import ColumnProfile, DatasetProfile, DType
from backend.planner.planner import LLMPlanner
from backend.summarizer.summarizer import LLMSummarizer
from backend.validator.validator import PlanValidator
from tests.test_llm import FakeLLMClient


class FakeRepository(BaseRepository):
    def load(self, path) -> list[str]:
        return ["test_ds"]

    def get_columns(self, dataset_id: str) -> list[str]:
        return ["revenue", "month"]

    def get_row_count(self, dataset_id: str) -> int:
        return 3

    def get_dataframe(self, dataset_id: str):
        import polars as pl

        return pl.DataFrame({"revenue": [100.0, 200.0, 300.0], "month": ["Jan", "Feb", "Mar"]})

    def list_datasets(self) -> list[str]:
        return ["test_ds"]


class ServiceFakeLLM(FakeLLMClient):
    """Fake LLM client that intercepts prompts to return specific json plans or routes."""

    def __init__(self, settings):
        super().__init__(settings)
        self.call_count = 0
        self.forced_response = None

    async def generate_json(self, prompt: str, **kwargs) -> dict[str, Any]:
        self.call_count += 1

        if self.forced_response:
            return self.forced_response

        # Detect if it is a summarizer call
        if "summarizer" in prompt.lower() or "results:" in prompt.lower():
            return {
                "summary": "We found a total of 600.0 in revenue.",
                "observations": ["Total revenue is 600.0.", "Month is Jan, Feb, Mar."],
            }

        # Extract user request from prompt
        msg = prompt.lower()
        if "user request:" in prompt.lower():
            parts = prompt.lower().split("user request:")
            if len(parts) > 1:
                msg = parts[1].split("conversation context:")[0].strip()

        # Inspect msg to simulate classification
        if "write me a poem" in msg:
            return {"intent_class": "out_of_scope"}
        elif msg in ("hi", "hello", "hey", "greeting"):
            return {"intent_class": "chitchat"}
        elif "calculate" in msg:
            return {"intent_class": "meta"}
        elif "break that down by" in msg:
            return {
                "intent_class": "follow_up",
                "plan": {
                    "steps": [
                        {
                            "operation": "group_agg",
                            "target_columns": [{"name": "revenue"}],
                            "group_by": [{"name": "month"}],
                            "filters": {},
                            "parameters": {},
                            "description": "Group aggregate revenue by month",
                        }
                    ],
                    "chart_preference": "bar",
                    "title": "Revenue by Month",
                    "explanation": "Group aggregate by month",
                },
                "resolved_turn_index": 0,
            }
        else:
            # Default analytical analysis response
            return {
                "intent_class": "analysis",
                "plan": {
                    "steps": [
                        {
                            "operation": "sum",
                            "target_columns": [{"name": "revenue"}],
                            "group_by": [],
                            "filters": {},
                            "parameters": {},
                            "description": "Sum of revenue",
                        }
                    ],
                    "chart_preference": "bar",
                    "title": "Total Revenue",
                    "explanation": "Sum of revenue column",
                },
            }


@pytest.fixture
def fake_profile():
    return DatasetProfile(
        dataset_id="test_ds",
        row_count=3,
        column_count=2,
        columns={
            "revenue": ColumnProfile(
                name="revenue",
                dtype=DType.NUMERIC,
                null_count=0,
                null_ratio=0.0,
                unique_count=100,
                cardinality_ratio=1.0,
                min_value=10.0,
                max_value=1000.0,
                mean=500.0,
                median=500.0,
                std=200.0,
            ),
            "month": ColumnProfile(
                name="month",
                dtype=DType.CATEGORICAL,
                null_count=0,
                null_ratio=0.0,
                unique_count=12,
                cardinality_ratio=0.1,
            ),
        },
    )


@pytest.fixture
def conversation_service(fake_profile):
    settings = Settings()
    llm = ServiceFakeLLM(settings)
    repo = FakeRepository()
    # Register mock dataframe
    import polars as pl

    df = pl.DataFrame({"revenue": [100.0, 200.0, 300.0], "month": ["Jan", "Feb", "Mar"]})
    repo.get_dataframe = lambda ds_id: df

    planner = LLMPlanner(llm)
    validator = PlanValidator()
    executor = PlanExecutor()
    builder = ChartBuilder(None)
    summarizer = LLMSummarizer(llm)

    return ConversationService(llm, repo, planner, validator, executor, builder, summarizer)


@pytest.mark.asyncio
async def test_validator_drops_reach_the_turn(conversation_service, fake_profile):
    """Rule 8: a step the Validator dropped must be recorded on the turn.

    The user asked for a column this dataset does not have. Dropping it is
    correct; dropping it silently is not — the drop has to travel far enough
    for the Summarizer to mention it and the UI to show it.
    """
    conv = Conversation(conversation_id="conv_drops", dataset_id="test_ds")
    conversation_service.llm.forced_response = {
        "intent_class": "analysis",
        "plan": {
            "steps": [
                {
                    "operation": "mean",
                    "target_columns": [{"name": "profit_margin"}],
                    "description": "Mean of a column this dataset does not have",
                },
                {
                    "operation": "sum",
                    "target_columns": [{"name": "revenue"}],
                    "description": "Sum of revenue",
                },
            ],
            "chart_preference": "bar",
            "title": "Profit margin and revenue",
            "explanation": "Two steps; the first references a missing column",
        },
        "resolved_turn_index": None,
    }

    turn = await conversation_service.process_message(
        "what is the mean profit margin and total revenue?", conv, fake_profile
    )

    dropped = turn.result_json["dropped_refs"]
    assert dropped, "the Validator's drop must not be discarded by the pipeline"
    assert any("profit_margin" in d["detail"] for d in dropped)


@pytest.mark.asyncio
async def test_deterministic_follow_up_resolutions(conversation_service, fake_profile):
    """Test deterministic reference resolution mutations."""
    conv = Conversation(conversation_id="conv_1", dataset_id="test_ds")

    # 1. Ask initial analysis
    turn1 = await conversation_service.process_message(
        "what is the total revenue?", conv, fake_profile
    )
    conv.add_turn(turn1)

    assert turn1.intent_class == IntentClass.ANALYSIS
    assert len(turn1.plan_json["steps"]) == 1
    assert turn1.plan_json["steps"][0]["target_columns"][0]["name"] == "revenue"

    # 2. Test "break that down by month"
    turn2 = await conversation_service.process_message(
        "break that down by month", conv, fake_profile
    )
    conv.add_turn(turn2)
    assert turn2.intent_class == IntentClass.FOLLOW_UP
    assert turn2.plan_json["steps"][0]["operation"] == OperationType.GROUP_AGG
    assert turn2.plan_json["steps"][0]["group_by"][0]["name"] == "month"


@pytest.mark.asyncio
async def test_outliers_persistence_and_lifting(conversation_service, fake_profile):
    """Verify that removing outliers persists filter steps until explicitly lifted."""
    conv = Conversation(conversation_id="conv_1", dataset_id="test_ds")

    # 1. Initial query
    turn1 = await conversation_service.process_message(
        "what is the average revenue?", conv, fake_profile
    )
    conv.add_turn(turn1)

    # 2. Remove outliers
    turn2 = await conversation_service.process_message("remove the outliers", conv, fake_profile)
    conv.add_turn(turn2)

    assert len(conv.pinned_filters) == 1
    assert conv.pinned_filters[0]["operation"] == OperationType.OUTLIERS_IQR.value

    # Verify outliers step prepended
    assert turn2.plan_json["steps"][0]["operation"] == OperationType.OUTLIERS_IQR.value

    # 3. Subsequent query - filter must still persist
    turn3 = await conversation_service.process_message("what is the sum now?", conv, fake_profile)
    conv.add_turn(turn3)
    assert turn3.plan_json["steps"][0]["operation"] == OperationType.OUTLIERS_IQR.value

    # 4. Lift/keep outliers
    turn4 = await conversation_service.process_message("keep the outliers", conv, fake_profile)
    conv.add_turn(turn4)
    assert len(conv.pinned_filters) == 0
    assert turn4.plan_json["steps"][0]["operation"] != OperationType.OUTLIERS_IQR.value


@pytest.mark.asyncio
async def test_clarifying_question_on_ambiguous_antecedents(conversation_service, fake_profile):
    """Verify service asks a clarifying question when resolution is ambiguous."""
    conv = Conversation(conversation_id="conv_1", dataset_id="test_ds")

    # 1. Make a turn
    turn1 = await conversation_service.process_message("average revenue?", conv, fake_profile)
    conv.add_turn(turn1)

    # 2. Ask something completely ambiguous to force clarification
    # We mock resolver to return None, and LLM to return follow_up without plan
    conversation_service.llm.forced_response = {"intent_class": "follow_up", "plan": None}

    turn2 = await conversation_service.process_message("it depends", conv, fake_profile)
    assert turn2.intent_class == IntentClass.CLARIFICATION
    assert "Did you mean to aggregate" in turn2.message
    assert conv.pending_clarification is not None


@pytest.mark.asyncio
async def test_provenance_and_out_of_scope_zero_llm_calls(conversation_service, fake_profile):
    """Assert provenance, meta, greetings, and out-of-scope queries spend zero LLM calls."""
    conv = Conversation(conversation_id="conv_1", dataset_id="test_ds")

    # 1. Analysis turn. "average revenue?" is resolved by the deterministic
    # planner (0 planning calls), leaving only the summarizer — well within the
    # 2-call budget. The exact count depends on whether the fast path fires, so
    # assert the invariant that actually matters.
    conversation_service.llm.call_count = 0
    turn1 = await conversation_service.process_message("average revenue?", conv, fake_profile)
    conv.add_turn(turn1)
    assert turn1.intent_class == IntentClass.ANALYSIS
    assert 0 < conversation_service.llm.call_count <= 2

    # 2. Ask for provenance (Zero LLM calls)
    conversation_service.llm.call_count = 0
    turn2 = await conversation_service.process_message(
        "how did you calculate that?", conv, fake_profile
    )
    assert turn2.intent_class == IntentClass.META
    assert "computed using the" in turn2.message
    assert conversation_service.llm.call_count == 0

    # 3. Out of scope (Zero LLM calls)
    conversation_service.llm.call_count = 0
    turn3 = await conversation_service.process_message("write me a poem", conv, fake_profile)
    assert turn3.intent_class == IntentClass.OUT_OF_SCOPE
    assert "I'm sorry, I can only help" in turn3.message
    assert conversation_service.llm.call_count == 0


@pytest.mark.asyncio
async def test_unclear_request_asks_with_suggestions(conversation_service, fake_profile):
    """When nothing survives validation, ask with concrete suggestions — never
    run a hollow fallback and return one meaningless row."""
    conv = Conversation(conversation_id="c_unclear", dataset_id="test_ds")
    conversation_service.llm.forced_response = {
        "intent_class": "analysis",
        "plan": {
            "steps": [
                {
                    "operation": "mean",
                    "target_columns": [{"name": "does_not_exist"}],
                    "description": "references a missing column",
                }
            ],
        },
    }

    turn = await conversation_service.process_message("do the thing", conv, fake_profile)

    assert turn.intent_class == IntentClass.CLARIFICATION
    assert turn.metadata["suggestions"], "must offer concrete, clickable analyses"
    assert any("revenue" in s for s in turn.metadata["suggestions"])


def test_context_window_compression_cap():
    """Verify that context window is compressed and stays strictly under cap at 30+ turns."""
    conv = Conversation(conversation_id="conv_1", dataset_id="test_ds")
    conv.dataset_columns = ["revenue", "month"]
    conv.dataset_summary = "Dataset summary info"

    # Add 40 turns
    for i in range(40):
        conv.add_turn(
            Turn(
                role=TurnRole.USER,
                message=f"Turn message {i} " + "long query word " * 20,
                intent_class=IntentClass.ANALYSIS,
                plan_summary="Sum of revenue",
                result_summary="result description",
            )
        )

    ctx = build_context_window(conv, cap_tokens=150)
    ctx_json = ctx.model_dump_json()
    token_count = len(ctx_json.split()) * 1.3

    # Token count must be strictly under 150 tokens
    assert token_count <= 150
    # Must have compressed oldest turns
    assert "..." in ctx.recent_turns[0].message


@pytest.mark.asyncio
async def test_graceful_degradation_when_offline(conversation_service, fake_profile):
    """Verify service degrades gracefully (serving templates) when Ollama is offline."""
    conv = Conversation(conversation_id="conv_1", dataset_id="test_ds")

    # Force LLM client to raise LLMError (offline/timeout)
    class OfflineLLM(FakeLLMClient):
        async def generate_json(self, *args, **kwargs):
            raise LLMError("Ollama connection refused")

    conversation_service.llm = OfflineLLM(Settings())
    conversation_service.summarizer._llm = conversation_service.llm

    # Message analysis turn
    turn = await conversation_service.process_message("total revenue?", conv, fake_profile)

    # Offline, it still serves a rich, specific answer computed from the
    # verified result (not a bland template, not a crash).
    assert turn.intent_class == IntentClass.ANALYSIS
    assert "revenue" in turn.message.lower()
    assert "skipped" not in turn.message
