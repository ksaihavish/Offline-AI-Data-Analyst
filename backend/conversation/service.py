import logging
from collections.abc import Awaitable, Callable
from typing import Any

from backend.cache.memory_cache import InMemoryCache
from backend.config.constants import CACHE_TTL_SECONDS
from backend.config.enums import IntentClass, TurnRole
from backend.conversation.resolver import ReferenceResolver
from backend.conversation.router import TurnRouter
from backend.interfaces.base_cache import BaseCache
from backend.interfaces.base_chart_builder import BaseChartBuilder
from backend.interfaces.base_executor import BaseExecutor
from backend.interfaces.base_llm_client import BaseLLMClient
from backend.interfaces.base_planner import BasePlanner
from backend.interfaces.base_repository import BaseRepository
from backend.interfaces.base_validator import BaseValidator
from backend.llm.exceptions import LLMError
from backend.llm.prompt_loader import load_prompt
from backend.models.conversation import Conversation, ConversationContext, Turn
from backend.models.plan import Plan, PlanStep
from backend.models.profile import DatasetProfile
from backend.models.result import ExecutionResult
from backend.planner.deterministic import DeterministicPlanner
from backend.services.hashing import context_signature, turn_cache_key
from backend.services.orchestrator import Orchestrator
from backend.summarizer.summarizer import LLMSummarizer

logger = logging.getLogger(__name__)

# Invoked with a short stage label ("planning", "computing", ...) so a caller
# streaming a turn can render live progress instead of a bare spinner.
StageCallback = Callable[[str], Awaitable[None]]


def build_context_window(conversation: Conversation, cap_tokens: int = 1200) -> ConversationContext:
    """Build a conversation context window capped under cap_tokens limit."""
    recent_turns = list(conversation.turns[-6:])

    while True:
        ctx = ConversationContext(
            conversation_id=conversation.conversation_id,
            dataset_id=conversation.dataset_id,
            recent_turns=recent_turns,
            dataset_columns=conversation.dataset_columns,
            dataset_summary=conversation.dataset_summary,
            pinned_filters=conversation.pinned_filters,
            pinned_groupings=conversation.pinned_groupings,
        )
        ctx_json = ctx.model_dump_json()
        # Word counts as token estimator (1 word = 1.3 tokens)
        token_estimate = len(ctx_json.split()) * 1.3

        if token_estimate <= cap_tokens or len(recent_turns) == 0:
            break

        # Compress the oldest turn
        oldest = recent_turns[0]
        can_compress_msg = len(oldest.message) > 50 and not oldest.message.endswith("...")
        can_compress_plan = len(oldest.plan_summary) > 20 and not oldest.plan_summary.endswith(
            "..."
        )
        can_compress_res = len(oldest.result_summary) > 20 and not oldest.result_summary.endswith(
            "..."
        )

        if can_compress_msg or can_compress_plan or can_compress_res:
            recent_turns[0] = oldest.model_copy(
                update={
                    "message": oldest.message[:50] + "..."
                    if len(oldest.message) > 50
                    else oldest.message,
                    "plan_summary": oldest.plan_summary[:20] + "..."
                    if len(oldest.plan_summary) > 20
                    else oldest.plan_summary,
                    "result_summary": oldest.result_summary[:20] + "..."
                    if len(oldest.result_summary) > 20
                    else oldest.result_summary,
                }
            )
        else:
            recent_turns.pop(0)

    return ConversationContext(
        conversation_id=conversation.conversation_id,
        dataset_id=conversation.dataset_id,
        recent_turns=recent_turns,
        dataset_columns=conversation.dataset_columns,
        dataset_summary=conversation.dataset_summary,
        pinned_filters=conversation.pinned_filters,
        pinned_groupings=conversation.pinned_groupings,
    )


class ConversationService:
    """Coordinates the Turn Router, Reference Resolver and the execution pipeline."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        repository: BaseRepository,
        planner: BasePlanner,
        validator: BaseValidator,
        executor: BaseExecutor,
        builder: BaseChartBuilder,
        summarizer: LLMSummarizer,
        cache: BaseCache | None = None,
        orchestrator: Orchestrator | None = None,
    ):
        self.llm = llm_client
        self.repository = repository
        self.planner = planner
        self.validator = validator
        self.executor = executor
        self.builder = builder
        self.summarizer = summarizer
        self.router = TurnRouter()
        self.resolver = ReferenceResolver()
        # Rules-based fast path tried before the LLM for common phrasings.
        self.deterministic = DeterministicPlanner()
        # The Orchestrator is the sole caller of the execution stages; the
        # service keeps only routing, resolution and clarification.
        self.cache = cache or InMemoryCache()
        self.orchestrator = orchestrator or Orchestrator(
            planner, validator, executor, builder, summarizer, self.cache, llm_client
        )

    async def process_message(
        self,
        message: str,
        conversation: Conversation,
        profile: DatasetProfile,
        on_stage: StageCallback | None = None,
    ) -> Turn:
        """Process one message, mutate conversation state, and return the Turn."""
        # Check dataset switch
        if conversation.dataset_id and conversation.dataset_id != profile.dataset_id:
            logger.info(
                "Dataset switched from %s to %s. Resetting context.",
                conversation.dataset_id,
                profile.dataset_id,
            )
            conversation.pinned_filters = []
            conversation.pinned_groupings = []
            conversation.pending_clarification = None
            conversation.dataset_id = profile.dataset_id

        conversation.dataset_id = profile.dataset_id
        conversation.dataset_columns = list(profile.columns.keys())
        conversation.dataset_summary = f"Dataset with {len(profile.columns)} columns."

        # 1. Classify code-first
        has_pending = conversation.pending_clarification is not None
        intent = self.router.classify_code_first(message, has_pending_clarification=has_pending)

        plan: Plan | None = None
        resolution_notes: str | None = None
        turn_metadata: dict[str, Any] = {}

        # If code-first classification was unsure (returned None), try the
        # deterministic planner first — a rules-based fast path that resolves the
        # common phrasings ("X by Y", "average of X", "top N", "correlation
        # between X and Y") with ZERO planning LLM calls. It returns None when
        # unsure, so ambiguous/compositional requests still fall to the LLM.
        if intent is None:
            det_plan = self.deterministic.parse(message, profile)
            if det_plan is not None:
                intent = IntentClass.ANALYSIS
                plan = det_plan

        # Still unsure -> the combined routing + planning LLM call (or cache).
        if intent is None:
            # An identical analysis message on the same dataset and active
            # state resolves to the same plan; serving it from the turn cache
            # skips the routing/planning LLM call entirely (0-call repeat).
            ctx_sig = context_signature(conversation.pinned_filters, conversation.pinned_groupings)
            tkey = turn_cache_key(profile.dataset_id, message, ctx_sig)
            cached_turn = self.cache.get(tkey)

            if cached_turn is not None:
                intent = IntentClass(cached_turn["intent"])
                if cached_turn.get("plan"):
                    plan = Plan.model_validate(cached_turn["plan"])
                resolved_idx = cached_turn.get("resolved_turn_index")
                if resolved_idx is not None:
                    resolution_notes = f"interpreting based on turn {resolved_idx}"
                    turn_metadata["resolved_turn_index"] = resolved_idx
            else:
                intent, plan, resolution_notes = await self._combined_route_and_plan(
                    message, conversation, profile, turn_metadata
                )
                if intent == IntentClass.ANALYSIS and plan is not None:
                    self.cache.set(
                        tkey,
                        {
                            "intent": intent.value,
                            "plan": plan.model_dump(),
                            "resolved_turn_index": turn_metadata.get("resolved_turn_index"),
                        },
                        ttl=CACHE_TTL_SECONDS,
                    )

        # 2. Process based on classified Intent
        if intent == IntentClass.CHITCHAT:
            return Turn(
                role=TurnRole.ASSISTANT,
                message=(
                    "Hello! I am your offline data analysis assistant. "
                    "How can I help you analyze your dataset today?"
                ),
                intent_class=IntentClass.CHITCHAT,
            )

        if intent == IntentClass.OUT_OF_SCOPE:
            return Turn(
                role=TurnRole.ASSISTANT,
                message=(
                    "I'm sorry, I can only help with data analysis tasks on your dataset. "
                    "Let me know if you have any questions about the columns or data."
                ),
                intent_class=IntentClass.OUT_OF_SCOPE,
            )

        if intent == IntentClass.META:
            response_msg = ""
            if any(k in message.lower() for k in ("column", "columns")):
                cols_list = ", ".join(conversation.dataset_columns)
                response_msg = f"The dataset columns are: {cols_list}."
            elif any(
                k in message.lower()
                for k in ("calculate", "get that number", "provenance", "calculation")
            ):
                # Find last turn with results
                last_res_turn = None
                for t in reversed(conversation.turns):
                    if t.result_json:
                        last_res_turn = t
                        break
                if last_res_turn and last_res_turn.result_json:
                    res = ExecutionResult.model_validate(last_res_turn.result_json)
                    op_name = res.operation or "unknown"
                    src_cols = ", ".join(res.source_columns)
                    response_msg = (
                        f"The last calculation was computed using the {op_name} "
                        f"operation on column(s): {src_cols}."
                    )
                else:
                    response_msg = "No prior data calculations were found in this conversation."
            else:
                response_msg = (
                    "I can perform statistical analysis, group aggregations, timeseries "
                    "resampling, outlier detection, and create charts on your dataset."
                )

            return Turn(
                role=TurnRole.ASSISTANT, message=response_msg, intent_class=IntentClass.META
            )

        if intent == IntentClass.CLARIFICATION:
            pending = conversation.pending_clarification
            if pending:
                # Merge user message or selection into pending plan
                pending_plan = Plan.model_validate(pending["pending_plan"])
                # Clear pending clarification
                conversation.pending_clarification = None
                # Execute the pending plan!
                return await self._execute_and_summarize(
                    pending_plan,
                    profile,
                    conversation,
                    "Resolved clarifying question.",
                    on_stage=on_stage,
                )
            else:
                return Turn(
                    role=TurnRole.ASSISTANT,
                    message="I'm not sure what we were clarifying. Please ask a new question.",
                    intent_class=IntentClass.UNKNOWN,
                )

        # 3. Reference resolution for Follow-up or Analysis
        if intent == IntentClass.FOLLOW_UP and not plan:
            # Deterministic reference resolution
            plan, resolution_notes = self.resolver.resolve_deterministically(
                message, conversation, conversation.dataset_columns
            )

            # If resolution is still unsure, ask clarifying question
            if not plan:
                conversation.pending_clarification = {
                    "question": "Did you mean the breakdown of columns or filtering the values?",
                    "pending_plan": self.planner._get_fallback_plan(profile).model_dump(),  # type: ignore[attr-defined]
                }
                return Turn(
                    role=TurnRole.ASSISTANT,
                    message="Did you mean to aggregate the sales column or group it by year?",
                    intent_class=IntentClass.CLARIFICATION,
                )

        if not plan:
            # Run planner as fallback
            ctx_window = build_context_window(conversation)
            plan = await self.planner.create_plan(message, ctx_window, profile)

        # Prepend any active/pinned filters to plan
        if conversation.pinned_filters and plan:
            new_steps = []
            for pf in conversation.pinned_filters:
                new_steps.append(PlanStep.model_validate(pf))
            new_steps.extend(plan.steps)
            plan = plan.model_copy(update={"steps": new_steps})

        # If nothing survives validation, the request wasn't understood. Ask a
        # clarifying question with concrete, clickable suggestions instead of
        # running a meaningless fallback and returning one hollow row.
        if plan is not None:
            checked, _ = self.validator.validate(plan, profile)
            if not checked.steps:
                return self._clarification_with_suggestions(profile)

        # 4. Execute and summarize
        if plan:
            return await self._execute_and_summarize(
                plan,
                profile,
                conversation,
                resolution_notes,
                turn_metadata,
                on_stage=on_stage,
            )

        return self._clarification_with_suggestions(profile)

    def _suggest_analyses(self, profile: DatasetProfile) -> list[str]:
        """Concrete analyses phrased with this dataset's real column names."""
        nums = profile.numeric_columns()
        cats = profile.categorical_columns()
        dates = profile.temporal_columns()
        suggestions: list[str] = []
        if nums and cats:
            suggestions.append(f"Average {nums[0]} by {cats[0]}")
        if nums and dates:
            suggestions.append(f"{nums[0]} over time")
        if len(nums) >= 2:
            suggestions.append(f"Correlation between {nums[0]} and {nums[1]}")
        if nums:
            suggestions.append(f"Distribution and outliers of {nums[0]}")
        if cats:
            suggestions.append(f"Count of records by {cats[0]}")
        return suggestions[:4]

    def _clarification_with_suggestions(self, profile: DatasetProfile) -> Turn:
        """A clarifying turn offering runnable analyses as quick-reply chips."""
        suggestions = self._suggest_analyses(profile)
        if suggestions:
            message = (
                "I couldn't tell which analysis you meant. Here are a few I can "
                "run on this dataset — pick one or rephrase your question:"
            )
        else:
            message = (
                "I couldn't tell which analysis you meant. Try naming a column "
                "and what to do with it, e.g. \"average of <column>\"."
            )
        return Turn(
            role=TurnRole.ASSISTANT,
            message=message,
            intent_class=IntentClass.CLARIFICATION,
            metadata={"suggestions": suggestions},
        )

    async def _combined_route_and_plan(
        self,
        message: str,
        conversation: Conversation,
        profile: DatasetProfile,
        turn_metadata: dict[str, Any],
    ) -> tuple[IntentClass, Plan | None, str | None]:
        """One LLM call that both classifies an ambiguous turn and plans it."""
        ctx_window = build_context_window(conversation)
        prompt_template = load_prompt("router")
        prompt = prompt_template.format(
            profile=profile.profile_json(),
            message=message,
            context=ctx_window.model_dump_json(),
        )

        plan: Plan | None = None
        resolution_notes: str | None = None
        try:
            response_json = await self.llm.generate_json(prompt)
            intent = IntentClass(response_json.get("intent_class", "analysis"))
            if (
                intent in (IntentClass.ANALYSIS, IntentClass.FOLLOW_UP)
                and response_json.get("plan") is not None
            ):
                plan = Plan.model_validate(response_json["plan"])
            resolved_idx = response_json.get("resolved_turn_index")
            if resolved_idx is not None:
                resolution_notes = f"interpreting based on turn {resolved_idx}"
                turn_metadata["resolved_turn_index"] = resolved_idx
        except (LLMError, Exception) as e:  # noqa: BLE001 - degrade, never crash
            logger.warning("Combined router/planner failed: %s. Using fallback.", e)
            intent = IntentClass.ANALYSIS
            plan = self.planner._get_fallback_plan(profile)  # type: ignore[attr-defined]

        return intent, plan, resolution_notes

    async def _execute_and_summarize(
        self,
        plan: Plan,
        profile: DatasetProfile,
        conversation: Conversation,
        resolution_notes: str | None = None,
        metadata: dict[str, Any] | None = None,
        on_stage: StageCallback | None = None,
    ) -> Turn:
        """Delegate execution to the Orchestrator and assemble the Turn."""
        if metadata is None:
            metadata = {}
        if resolution_notes:
            metadata["resolution_notes"] = resolution_notes

        df = self.repository.get_dataframe(profile.dataset_id)
        outcome = await self.orchestrator.run(
            profile=profile,
            dataframe=df,
            content_hash=profile.dataset_id,
            resolved_plan=plan,
            on_stage=on_stage,
        )

        clean_plan = outcome.plan
        result = outcome.result
        dash = outcome.dashboard

        # Format the user response message
        msg_text = outcome.summary
        if resolution_notes:
            msg_text = f"({resolution_notes})\n\n{msg_text}"

        if outcome.observations:
            msg_text += "\n\nObservations:\n" + "\n".join(f"- {o}" for o in outcome.observations)

        metadata["trace"] = outcome.trace.model_dump()
        # The full DashboardSpec (charts + KPIs, values embedded) travels on the
        # turn so the API can serve the pinned analysis panel without recomputing.
        metadata["dashboard"] = dash.model_dump(mode="json")

        # Save turn state for history
        assistant_turn = Turn(
            role=TurnRole.ASSISTANT,
            message=msg_text,
            intent_class=IntentClass.ANALYSIS if not resolution_notes else IntentClass.FOLLOW_UP,
            plan_summary=clean_plan.explanation or "Data calculation plan",
            result_summary=f"Result with {result.row_count} rows.",
            chart_ids=[c.chart_type.value for c in dash.charts],
            plan_json=clean_plan.model_dump(),
            result_json=result.model_dump(),
            metadata=metadata,
        )

        return assistant_turn
