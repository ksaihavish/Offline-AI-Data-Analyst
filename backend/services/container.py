"""Composition root.

Builds every concrete stage once and wires the ConversationService and
Orchestrator. This is the ONLY place outside the stages themselves that
imports them — the API layer depends on this module, never on a stage, so the
import-graph rule (api/ never imports a stage directly) holds.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.api.store import ConversationStore
from backend.charts.builder import ChartBuilder
from backend.config.settings import Settings
from backend.conversation.service import ConversationService
from backend.executor.executor import PlanExecutor
from backend.interfaces.base_cache import BaseCache
from backend.interfaces.base_repository import BaseRepository
from backend.llm.client import OllamaClient
from backend.planner.planner import LLMPlanner
from backend.profiler.profiler import PolarsProfiler
from backend.services.orchestrator import Orchestrator
from backend.summarizer.summarizer import LLMSummarizer
from backend.validator.validator import PlanValidator


@dataclass
class AppServices:
    """The wired application graph, held on app.state."""

    settings: Settings
    llm: OllamaClient
    repository: BaseRepository
    profiler: PolarsProfiler
    cache: BaseCache
    service: ConversationService
    orchestrator: Orchestrator
    store: ConversationStore


def build_services(
    settings: Settings | None = None,
    cache: BaseCache | None = None,
    llm: OllamaClient | None = None,
) -> AppServices:
    """Wire the full graph. Pass a cache/llm to override the live defaults (tests)."""
    settings = settings or Settings()

    # Imported here so a test that injects a FakeRepository need not touch disk.
    from backend.storage.repository import LocalRepository

    if cache is None:
        from backend.cache.disk_cache import DiskBackedCache

        cache = DiskBackedCache(settings.cache_dir / "orchestrator")

    llm = llm or OllamaClient(settings)
    repository = LocalRepository(settings.dataset_dir)
    profiler = PolarsProfiler()
    planner = LLMPlanner(llm)
    validator = PlanValidator()
    executor = PlanExecutor()
    builder = ChartBuilder()
    summarizer = LLMSummarizer(llm)

    orchestrator = Orchestrator(planner, validator, executor, builder, summarizer, cache, llm)
    service = ConversationService(
        llm,
        repository,
        planner,
        validator,
        executor,
        builder,
        summarizer,
        cache=cache,
        orchestrator=orchestrator,
    )
    return AppServices(
        settings=settings,
        llm=llm,
        repository=repository,
        profiler=profiler,
        cache=cache,
        service=service,
        orchestrator=orchestrator,
        store=ConversationStore(),
    )
