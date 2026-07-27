"""Conversation routes: create, fetch transcript, and stream a turn (SSE)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from backend.api.deps import active_filters, get_services, turn_to_view
from backend.api.errors import NotFoundError
from backend.api.schemas import (
    ConversationCreateRequest,
    ConversationInfo,
    MessageRequest,
    TranscriptResponse,
)
from backend.services.container import AppServices

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


def _sse(event: str, data: object) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _reply_chunks(message: str) -> list[str]:
    """Split a reply into word chunks so the client can stream it in."""
    words = message.split(" ")
    return [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]


@router.post("", response_model=ConversationInfo, status_code=201)
async def create_conversation(
    body: ConversationCreateRequest, services: AppServices = Depends(get_services)
) -> ConversationInfo:
    record = services.store.get_dataset(body.dataset_id)
    if record is None:
        raise NotFoundError(f"Dataset '{body.dataset_id}' is not registered.")
    conv = services.store.create_conversation(body.dataset_id)
    return ConversationInfo(
        conversation_id=conv.conversation_id,
        dataset_id=conv.dataset_id,
        dataset_name=record.name,
    )


@router.get("/{conversation_id}", response_model=TranscriptResponse)
async def get_transcript(
    conversation_id: str, services: AppServices = Depends(get_services)
) -> TranscriptResponse:
    conv = services.store.get_conversation(conversation_id)
    if conv is None:
        raise NotFoundError(f"Conversation '{conversation_id}' not found.")
    return TranscriptResponse(
        conversation_id=conv.conversation_id,
        dataset_id=conv.dataset_id,
        turns=[turn_to_view(t) for t in conv.turns],
        active_filters=active_filters(conv),
    )


@router.post("/{conversation_id}/messages")
async def post_message(
    conversation_id: str,
    body: MessageRequest,
    services: AppServices = Depends(get_services),
) -> StreamingResponse:
    """Process one message and stream the turn: stages -> reply -> charts -> trace."""
    conv = services.store.get_conversation(conversation_id)
    if conv is None:
        raise NotFoundError(f"Conversation '{conversation_id}' not found.")
    record = services.store.get_dataset(conv.dataset_id)
    if record is None:
        raise NotFoundError(f"Dataset '{conv.dataset_id}' is not registered.")

    profile = record.profile
    text = body.text
    services.store.add_user_turn(conv, text)

    async def event_stream() -> AsyncIterator[str]:
        queue: asyncio.Queue[tuple[str, object] | None] = asyncio.Queue()

        async def on_stage(name: str) -> None:
            await queue.put(("stage", {"stage": name}))

        async def worker() -> None:
            # Budget is per-turn; the counter must start clean each message.
            services.llm.reset_call_count()
            try:
                await on_stage("profiling")
                turn = await services.service.process_message(
                    text, conv, profile, on_stage=on_stage
                )
                turn_id = services.store.add_assistant_turn(conv, turn)
                view = turn_to_view(turn)

                for chunk in _reply_chunks(turn.message):
                    await queue.put(("reply", {"text": chunk}))

                await queue.put(
                    (
                        "charts",
                        {
                            "turn_id": turn_id,
                            "intent_class": view.intent_class,
                            "resolved_reference": view.resolved_reference,
                            "dropped_refs": view.dropped_refs,
                            "dashboard": view.dashboard.model_dump(mode="json")
                            if view.dashboard
                            else None,
                            "active_filters": [f.model_dump() for f in active_filters(conv)],
                            "suggestions": view.suggestions,
                        },
                    )
                )
                await queue.put(("trace", view.trace or {}))
                await queue.put(("done", {"turn_id": turn_id}))
            except Exception as exc:  # noqa: BLE001 - stream a structured error, never 500 mid-stream
                logger.exception("Turn failed: %s", exc)
                await queue.put(
                    (
                        "error",
                        {"code": "turn_failed", "message": "The turn could not be completed."},
                    )
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(worker())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event, data = item
                yield _sse(event, data)
        finally:
            await task

    return StreamingResponse(event_stream(), media_type="text/event-stream")
