"""Turn routes: how a number in a turn was computed (provenance)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.api.deps import get_services
from backend.api.errors import NotFoundError
from backend.api.schemas import NumberProvenance, ProvenanceResponse
from backend.services.container import AppServices

router = APIRouter(prefix="/api/turns", tags=["turns"])


@router.get("/{turn_id}/provenance", response_model=ProvenanceResponse)
async def get_provenance(
    turn_id: str, services: AppServices = Depends(get_services)
) -> ProvenanceResponse:
    """Return the operation + columns behind the numbers in a turn."""
    record = services.store.get_turn(turn_id)
    if record is None:
        raise NotFoundError(f"Turn '{turn_id}' not found.")

    _, turn = record
    result = turn.result_json or {}
    plan = turn.plan_json or {}
    return ProvenanceResponse(
        turn_id=turn_id,
        provenance=NumberProvenance(
            operation=result.get("operation"),
            source_columns=result.get("source_columns", []),
            aggregations_applied=result.get("aggregations_applied", []),
            columns=result.get("columns", []),
            row_count=result.get("row_count", 0),
            plan_steps=plan.get("steps", []),
            dropped_refs=result.get("dropped_refs", []),
        ),
    )
