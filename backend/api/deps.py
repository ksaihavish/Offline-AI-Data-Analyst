"""FastAPI dependencies and DTO mappers.

Depends only on services + models — never on a pipeline stage.
"""

from __future__ import annotations

from typing import cast

from fastapi import Request

from backend.api.schemas import ActiveFilter, TurnView
from backend.config.enums import OperationType
from backend.models.conversation import Conversation, Turn
from backend.services.container import AppServices


def get_services(request: Request) -> AppServices:
    """Return the wired application graph held on app.state."""
    return cast(AppServices, request.app.state.services)


def active_filters(conversation: Conversation) -> list[ActiveFilter]:
    """Render the conversation's pinned filters as dismissable chip views.

    Only filters the pipeline can lift by message are surfaced as chips, so a
    dismiss always maps to a real lift-filter turn.
    """
    chips: list[ActiveFilter] = []
    for pf in conversation.pinned_filters:
        if pf.get("operation") == OperationType.OUTLIERS_IQR.value:
            chips.append(ActiveFilter(label="outliers removed", lift_message="keep the outliers"))
    return chips


def turn_to_view(turn: Turn) -> TurnView:
    """Map a domain Turn to its wire view, surfacing dashboard + provenance."""
    meta = turn.metadata or {}
    dashboard = meta.get("dashboard")
    result_json = turn.result_json or {}
    return TurnView(
        turn_id=meta.get("turn_id"),
        role=turn.role.value,
        message=turn.message,
        intent_class=turn.intent_class.value,
        plan_summary=turn.plan_summary,
        resolved_reference=meta.get("resolution_notes"),
        dropped_refs=result_json.get("dropped_refs", []),
        dashboard=dashboard,
        has_provenance=bool(result_json.get("operation") or result_json.get("source_columns")),
        suggestions=meta.get("suggestions", []),
        trace=meta.get("trace"),
    )
