"""Per-run execution trace.

A TurnTrace records how long each orchestrator stage took and how many LLM
calls the turn spent. Timings are diagnostic only — they never feed a
decision, so determinism (Rule 7) is preserved.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel, Field


class StageTiming(BaseModel):
    """Wall-clock duration of a single named stage, in milliseconds."""

    stage: str
    ms: float = Field(ge=0.0)


class TurnTrace(BaseModel):
    """Diagnostic trace for one orchestrated turn."""

    stages: list[StageTiming] = Field(default_factory=list)
    llm_calls: int = Field(default=0, ge=0)
    cache_hit: bool = False

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a stage and append its duration on exit."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.stages.append(StageTiming(stage=name, ms=round(elapsed_ms, 3)))
