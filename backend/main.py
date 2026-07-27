"""FastAPI application entry point.

Wires the composition root onto app.state and mounts the routers. The API layer
imports only services + models — never a pipeline stage.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import (
    routes_conversations,
    routes_datasets,
    routes_health,
    routes_turns,
)
from backend.api.errors import register_error_handlers
from backend.config.constants import CORS_ORIGIN
from backend.services.container import AppServices, build_services


def create_app(services: AppServices | None = None) -> FastAPI:
    """Build the app. Pass a pre-wired graph (tests); otherwise build on startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or build_services()
        yield

    app = FastAPI(
        title="Offline Data Analysis Chatbot",
        description="Local, offline, single-user data-analysis chatbot.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[CORS_ORIGIN],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_error_handlers(app)
    app.include_router(routes_health.router)
    app.include_router(routes_datasets.router)
    app.include_router(routes_conversations.router)
    app.include_router(routes_turns.router)
    return app


app = create_app()
