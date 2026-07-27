"""Execution result models.

ExecutionResult carries the deterministic output of the Executor.
DroppedRef records why a plan step was dropped by the Validator.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.config.enums import DropReason


class DroppedRef(BaseModel):
    """A plan step that was dropped, with the reason."""

    step_index: int = Field(ge=0)
    reason: DropReason
    detail: str = Field(default="", max_length=500)
    original_step_description: str = ""


class ExecutionResult(BaseModel):
    """The deterministic output of the Executor stage."""

    data: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Result rows as list of dicts",
    )
    columns: list[str] = Field(
        default_factory=list,
        description="Column names in the result",
    )
    row_count: int = Field(default=0, ge=0)
    dropped_refs: list[DroppedRef] = Field(
        default_factory=list,
        description="Steps that were dropped by the Validator",
    )
    source_columns: list[str] = Field(
        default_factory=list,
        description="Original dataset columns used in computation",
    )
    aggregations_applied: list[str] = Field(
        default_factory=list,
        description="Names of aggregation functions applied",
    )
    step_id: int | None = Field(default=None, description="The ID/index of the final executed step")
    operation: str | None = Field(
        default=None, description="The operation name of the final executed step"
    )
    is_empty: bool = False

    def summary_stats(self) -> dict[str, Any]:
        """Return a compact summary suitable for the Replier."""
        return {
            "row_count": self.row_count,
            "columns": self.columns,
            "dropped_count": len(self.dropped_refs),
            "is_empty": self.is_empty,
        }
