"""Conversation models.

ConversationContext is the compact window fed to the Planner.
Fully defined in Phase 6.5; stub now.
"""

from typing import Any

from pydantic import BaseModel, Field

from backend.config.enums import IntentClass, TurnRole


class Turn(BaseModel):
    """A single turn in a conversation."""

    role: TurnRole
    message: str = ""
    intent_class: IntentClass = IntentClass.UNKNOWN
    plan_summary: str = ""
    result_summary: str = ""
    chart_ids: list[str] = Field(default_factory=list)
    plan_json: dict[str, Any] | None = None
    result_json: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Conversation(BaseModel):
    """The full conversation history and state."""

    conversation_id: str = ""
    dataset_id: str = ""
    turns: list[Turn] = Field(default_factory=list)
    dataset_columns: list[str] = Field(default_factory=list)
    dataset_summary: str = ""
    pinned_filters: list[dict[str, Any]] = Field(default_factory=list)
    pinned_groupings: list[dict[str, Any]] = Field(default_factory=list)
    pending_clarification: dict[str, Any] | None = None

    def add_turn(self, turn: Turn) -> None:
        """Append a turn to the conversation."""
        self.turns.append(turn)


class ConversationContext(BaseModel):
    """Compact context window fed to the Planner."""

    conversation_id: str = ""
    dataset_id: str = ""
    recent_turns: list[Turn] = Field(
        default_factory=list,
        description="Last N turns for context",
    )
    dataset_columns: list[str] = Field(
        default_factory=list,
        description="Available column names",
    )
    dataset_summary: str = Field(
        default="",
        description="Brief statistical summary of the dataset",
    )
    pinned_filters: list[dict[str, Any]] = Field(default_factory=list)
    pinned_groupings: list[dict[str, Any]] = Field(default_factory=list)
