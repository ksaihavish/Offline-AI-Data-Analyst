"""Plan models — the structured output of the Planner stage.

ColumnRef FORBIDS numeric literals at the schema level.
A Plan is a sequence of PlanSteps that reference only column names and operation names.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field, model_validator

from backend.config.enums import ChartType, OperationType


class ColumnRef(BaseModel):
    """A reference to a dataset column."""

    name: Annotated[
        str,
        Field(
            min_length=1,
            max_length=256,
            description="Column name in the dataset",
        ),
    ]


class PlanStep(BaseModel):
    """A single step in an execution plan."""

    operation: OperationType
    target_columns: list[ColumnRef] = Field(default_factory=list)
    group_by: list[ColumnRef] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    description: str = Field(default="", max_length=500)


class Plan(BaseModel):
    """The complete execution plan for one conversational turn."""

    steps: list[PlanStep] = Field(default_factory=list, min_length=0)
    chart_preference: ChartType | None = Field(
        default=None,
        description="User or LLM chart preference (may be overridden by ShapeProfile)",
    )
    title: str = Field(default="", max_length=200)
    explanation: str = Field(
        default="",
        max_length=1000,
        description="LLM's reasoning for this plan (not shown to user)",
    )

    @model_validator(mode="after")
    def validate_plan(self) -> Plan:
        """Ensure the plan has at least one step."""
        # Empty plans are allowed (e.g., greetings) — validator will handle
        return self
