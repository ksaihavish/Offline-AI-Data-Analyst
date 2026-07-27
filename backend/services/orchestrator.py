"""The Orchestrator — the one thin coordinator of the execution stages.

It is the ONLY caller of the Validator, Executor, ChartBuilder and Summarizer
(the Planner is invoked only when the caller has no pre-resolved plan). It owns
the cache and the per-run trace; nothing else touches those stages directly.

Pipeline: (plan) -> validate -> dashboard-cache check -> execute
          -> shape+charts -> summarize+guard -> DashboardSpec.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import polars as pl

from backend.config.constants import CACHE_TTL_SECONDS
from backend.interfaces.base_cache import BaseCache
from backend.interfaces.base_chart_builder import BaseChartBuilder
from backend.interfaces.base_executor import BaseExecutor
from backend.interfaces.base_llm_client import BaseLLMClient
from backend.interfaces.base_planner import BasePlanner
from backend.interfaces.base_validator import BaseValidator
from backend.models.chart import DashboardSpec
from backend.models.conversation import ConversationContext
from backend.models.plan import Plan
from backend.models.profile import DatasetProfile
from backend.models.result import DroppedRef, ExecutionResult
from backend.models.trace import TurnTrace
from backend.services.hashing import dashboard_cache_key, plan_hash
from backend.summarizer.summarizer import LLMSummarizer


@dataclass
class OrchestratorResult:
    """Everything one orchestrated turn produced, plus its trace."""

    plan: Plan
    result: ExecutionResult
    dashboard: DashboardSpec
    summary: str
    observations: list[str] = field(default_factory=list)
    dropped_refs: list[DroppedRef] = field(default_factory=list)
    trace: TurnTrace = field(default_factory=TurnTrace)
    plan_hash: str = ""
    cache_hit: bool = False


class Orchestrator:
    """Coordinates the deterministic execution stages behind one entry point."""

    def __init__(
        self,
        planner: BasePlanner,
        validator: BaseValidator,
        executor: BaseExecutor,
        builder: BaseChartBuilder,
        summarizer: LLMSummarizer,
        cache: BaseCache,
        llm_client: BaseLLMClient,
        cache_ttl: int = CACHE_TTL_SECONDS,
    ) -> None:
        self._planner = planner
        self._validator = validator
        self._executor = executor
        self._builder = builder
        self._summarizer = summarizer
        self._cache = cache
        self._llm = llm_client
        self._cache_ttl = cache_ttl

    async def run(
        self,
        *,
        profile: DatasetProfile,
        dataframe: pl.DataFrame,
        content_hash: str,
        message: str | None = None,
        context: ConversationContext | None = None,
        resolved_plan: Plan | None = None,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> OrchestratorResult:
        """Run the pipeline for one turn. Returns results + a per-run trace."""
        trace = TurnTrace()
        calls_at_start = self._llm.get_call_count()

        async def emit(label: str) -> None:
            if on_stage is not None:
                await on_stage(label)

        # --- PLAN ---------------------------------------------------------
        await emit("planning")
        with trace.stage("plan"):
            if resolved_plan is not None:
                plan = resolved_plan
            elif message is not None and context is not None:
                plan = await self._planner.create_plan(message, context, profile)
            else:
                plan = Plan()

        # --- VALIDATE -----------------------------------------------------
        with trace.stage("validate"):
            clean_plan, dropped = self._validator.validate(plan, profile)

        digest = plan_hash(clean_plan)
        key = dashboard_cache_key(content_hash, digest)

        cached = self._cache.get(key)
        if cached is not None:
            result = ExecutionResult.model_validate(cached["result"])
            dashboard = DashboardSpec.model_validate(cached["dashboard"])
            trace.cache_hit = True
            trace.llm_calls = self._llm.get_call_count() - calls_at_start
            return OrchestratorResult(
                plan=clean_plan,
                result=result,
                dashboard=dashboard,
                summary=cached["summary"],
                observations=list(cached["observations"]),
                dropped_refs=list(result.dropped_refs),
                trace=trace,
                plan_hash=digest,
                cache_hit=True,
            )

        # --- EXECUTE ------------------------------------------------------
        await emit("computing")
        with trace.stage("execute"):
            result = self._executor.execute(clean_plan, dataframe)
            # The Validator's drops only exist here; merge them so the
            # Summarizer can own up to the parts of the question it skipped.
            if dropped:
                result = result.model_copy(
                    update={"dropped_refs": [*dropped, *result.dropped_refs]}
                )

        # --- SHAPE + CHARTS ----------------------------------------------
        with trace.stage("charts"):
            # build_dashboard is on the concrete builder; the interface exposes
            # build()/compute_shape(). The orchestrator names no concrete class,
            # so it relies on the duck-typed method here (Rule 3: interfaces are
            # never modified to add this).
            dashboard = self._builder.build_dashboard(result, clean_plan)  # type: ignore[attr-defined]

        # --- SUMMARIZE (+ Guard, inside the Summarizer) ------------------
        await emit("writing")
        with trace.stage("summarize"):
            summary_data = await self._summarizer.summarize(result, dashboard.charts)

        summary = summary_data["summary"]
        observations = list(summary_data.get("observations", []))

        self._cache.set(
            key,
            {
                "result": result.model_dump(),
                "dashboard": dashboard.model_dump(),
                "summary": summary,
                "observations": observations,
            },
            ttl=self._cache_ttl,
        )

        trace.llm_calls = self._llm.get_call_count() - calls_at_start
        return OrchestratorResult(
            plan=clean_plan,
            result=result,
            dashboard=dashboard,
            summary=summary,
            observations=observations,
            dropped_refs=list(result.dropped_refs),
            trace=trace,
            plan_hash=digest,
            cache_hit=False,
        )
