"""Health route: reports Ollama reachability and model availability."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.api.deps import get_services
from backend.api.schemas import HealthResponse
from backend.services.container import AppServices

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
async def healthz(services: AppServices = Depends(get_services)) -> HealthResponse:
    """Liveness plus model status — the UI stays usable when the model is down."""
    ollama_up = await services.llm.health()
    return HealthResponse(
        status="ok" if ollama_up else "degraded",
        ollama=ollama_up,
        model=services.settings.model,
        model_available=ollama_up,
    )
