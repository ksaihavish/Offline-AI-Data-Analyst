"""Test the LLM call budget: max 2 calls per turn (Rule 2).

Cached or non-analytical turns must cost less. Uses FakeLLMClient to count.
"""

import pytest

from backend.charts.builder import ChartBuilder
from backend.config.constants import MAX_LLM_CALLS_PER_TURN
from backend.config.enums import IntentClass
from backend.conversation.service import ConversationService
from backend.executor.executor import PlanExecutor
from backend.models.conversation import Conversation
from backend.planner.planner import LLMPlanner
from backend.summarizer.summarizer import LLMSummarizer
from backend.validator.validator import PlanValidator


@pytest.fixture
def service(fake_llm, fake_repository) -> ConversationService:
    """The Phase 6 pipeline wired with fakes for the LLM and the repository."""
    return ConversationService(
        llm_client=fake_llm,
        repository=fake_repository,
        planner=LLMPlanner(fake_llm),
        validator=PlanValidator(),
        executor=PlanExecutor(),
        builder=ChartBuilder(),
        summarizer=LLMSummarizer(fake_llm),
    )


@pytest.fixture
def conversation(sample_profile) -> Conversation:
    return Conversation(conversation_id="conv-budget", dataset_id=sample_profile.dataset_id)


async def test_analytical_turn_uses_at_most_two_calls(
    service, fake_llm, conversation, sample_profile
):
    """An analytical turn must use at most MAX_LLM_CALLS_PER_TURN calls."""
    await service.process_message("compare revenue by region", conversation, sample_profile)

    assert fake_llm.get_call_count() <= MAX_LLM_CALLS_PER_TURN


async def test_greeting_turn_uses_zero_calls(service, fake_llm, conversation, sample_profile):
    """A greeting is classified in code and must cost nothing."""
    turn = await service.process_message("hello", conversation, sample_profile)

    assert turn.intent_class == IntentClass.CHITCHAT
    assert fake_llm.get_call_count() == 0


async def test_meta_turn_uses_zero_calls(service, fake_llm, conversation, sample_profile):
    """A meta question is answered from state the system already holds."""
    turn = await service.process_message(
        "what columns are in the dataset?", conversation, sample_profile
    )

    assert turn.intent_class == IntentClass.META
    assert fake_llm.get_call_count() == 0
    assert "revenue" in turn.message


async def test_out_of_scope_turn_uses_zero_calls(service, fake_llm, conversation, sample_profile):
    """An out-of-scope request is refused in code, for free."""
    turn = await service.process_message("write me a poem", conversation, sample_profile)

    assert turn.intent_class == IntentClass.OUT_OF_SCOPE
    assert fake_llm.get_call_count() == 0


async def test_analysis_phrased_as_help_is_not_meta(
    service, fake_llm, conversation, sample_profile
):
    """'help me compare X by Y' is an analysis request, not a capabilities query.

    The word 'help' must not divert a real question into a canned blurb.
    """
    turn = await service.process_message(
        "help me compare revenue by region", conversation, sample_profile
    )

    assert turn.intent_class != IntentClass.META
    assert fake_llm.get_call_count() <= MAX_LLM_CALLS_PER_TURN


async def test_analysis_phrased_as_tell_me_is_not_refused(service, conversation, sample_profile):
    """'tell me a breakdown of revenue' must not be refused as out-of-scope."""
    turn = await service.process_message(
        "tell me a breakdown of revenue by region", conversation, sample_profile
    )

    assert turn.intent_class != IntentClass.OUT_OF_SCOPE


def test_fake_llm_counts_calls(fake_llm):
    """Verify that FakeLLMClient tracks call counts correctly."""
    assert fake_llm.get_call_count() == 0
    import asyncio

    asyncio.run(fake_llm.generate("test"))
    assert fake_llm.get_call_count() == 1
    asyncio.run(fake_llm.generate_json("test"))
    assert fake_llm.get_call_count() == 2
    fake_llm.reset_call_count()
    assert fake_llm.get_call_count() == 0
