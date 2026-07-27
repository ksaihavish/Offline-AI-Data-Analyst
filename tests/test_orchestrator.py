"""Orchestrator tests: stage order, per-run trace, and the cache contract.

Uses the FakeLLMClient so the LLM call count is deterministic and offline.
"""

from __future__ import annotations

import polars as pl

from backend.cache.memory_cache import InMemoryCache
from backend.charts.builder import ChartBuilder
from backend.executor.executor import PlanExecutor
from backend.models.profile import DatasetProfile
from backend.planner.planner import LLMPlanner
from backend.services.orchestrator import Orchestrator
from backend.summarizer.summarizer import LLMSummarizer
from backend.validator.validator import PlanValidator


def _make(fake_llm, cache: InMemoryCache | None = None) -> tuple[Orchestrator, InMemoryCache]:
    cache = cache or InMemoryCache()
    orch = Orchestrator(
        LLMPlanner(fake_llm),
        PlanValidator(),
        PlanExecutor(),
        ChartBuilder(),
        LLMSummarizer(fake_llm),
        cache,
        fake_llm,
    )
    return orch, cache


async def test_run_produces_dashboard_and_ordered_trace(
    fake_llm, sample_profile: DatasetProfile, sample_df: pl.DataFrame, sample_plan
):
    orch, _ = _make(fake_llm)
    result = await orch.run(
        profile=sample_profile,
        dataframe=sample_df,
        content_hash=sample_profile.dataset_id,
        resolved_plan=sample_plan,
    )

    assert result.dashboard.charts, "an analysis turn must produce at least one chart"
    assert result.summary
    assert result.cache_hit is False
    # Summarizer is the only LLM call when the plan is already resolved.
    assert result.trace.llm_calls == 1
    assert [s.stage for s in result.trace.stages] == [
        "plan",
        "validate",
        "execute",
        "charts",
        "summarize",
    ]


async def test_identical_turn_is_a_cache_hit_with_zero_calls(
    fake_llm, sample_profile: DatasetProfile, sample_df: pl.DataFrame, sample_plan
):
    orch, _ = _make(fake_llm)
    kwargs = dict(
        profile=sample_profile,
        dataframe=sample_df,
        content_hash=sample_profile.dataset_id,
        resolved_plan=sample_plan,
    )
    first = await orch.run(**kwargs)
    assert first.cache_hit is False

    fake_llm.reset_call_count()
    second = await orch.run(**kwargs)

    assert second.cache_hit is True
    assert second.trace.llm_calls == 0
    assert fake_llm.get_call_count() == 0
    # Same computed answer, served from cache.
    assert second.summary == first.summary
    assert second.plan_hash == first.plan_hash


async def test_run_from_message_invokes_planner(
    fake_llm, sample_profile: DatasetProfile, sample_df: pl.DataFrame, sample_context
):
    orch, _ = _make(fake_llm)
    result = await orch.run(
        profile=sample_profile,
        dataframe=sample_df,
        content_hash=sample_profile.dataset_id,
        message="compare revenue by region",
        context=sample_context,
    )
    # Planner (1) + Summarizer (1) — still within the 2-call budget.
    assert result.trace.llm_calls == 2
    assert result.dashboard.charts


async def test_stage_progress_is_emitted_live(
    fake_llm, sample_profile: DatasetProfile, sample_df: pl.DataFrame, sample_plan
):
    orch, _ = _make(fake_llm)
    seen: list[str] = []

    async def on_stage(name: str) -> None:
        seen.append(name)

    await orch.run(
        profile=sample_profile,
        dataframe=sample_df,
        content_hash=sample_profile.dataset_id,
        resolved_plan=sample_plan,
        on_stage=on_stage,
    )
    assert seen == ["planning", "computing", "writing"]
