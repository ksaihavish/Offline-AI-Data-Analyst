"""Test that the application is fully offline.

Monkeypatch socket: any connect except 127.0.0.1:11434 must fail.
xfail until the full pipeline is wired.
"""

import socket
from unittest.mock import patch

import pytest

ALLOWED_HOST = "127.0.0.1"
ALLOWED_PORT = 11434


def _guarded_connect(self, address):
    """Only allow connections to localhost:11434."""
    if isinstance(address, tuple) and len(address) == 2:
        host, port = address
        if host == ALLOWED_HOST and port == ALLOWED_PORT:
            return _original_connect(self, address)
    raise ConnectionError(
        f"Offline test: blocked connection to {address}. "
        f"Only {ALLOWED_HOST}:{ALLOWED_PORT} is allowed."
    )


_original_connect = socket.socket.connect


async def test_no_external_connections(fake_llm, fake_repository, sample_profile):
    """A full pipeline turn must not connect to any host except localhost:11434.

    Every stage but the LLM client is local by construction; this pins that
    none of them grows a network call by accident.
    """
    from backend.charts.builder import ChartBuilder
    from backend.conversation.service import ConversationService
    from backend.executor.executor import PlanExecutor
    from backend.models.conversation import Conversation
    from backend.planner.planner import LLMPlanner
    from backend.summarizer.summarizer import LLMSummarizer
    from backend.validator.validator import PlanValidator

    service = ConversationService(
        llm_client=fake_llm,
        repository=fake_repository,
        planner=LLMPlanner(fake_llm),
        validator=PlanValidator(),
        executor=PlanExecutor(),
        builder=ChartBuilder(),
        summarizer=LLMSummarizer(fake_llm),
    )
    conversation = Conversation(
        conversation_id="conv-offline", dataset_id=sample_profile.dataset_id
    )

    with patch.object(socket.socket, "connect", _guarded_connect):
        turn = await service.process_message(
            "compare revenue by region", conversation, sample_profile
        )

    assert turn.message


def test_settings_enforce_localhost_only():
    """Settings must reject non-localhost Ollama hosts."""
    from pydantic import ValidationError

    from backend.config.settings import Settings

    with pytest.raises(ValidationError):
        Settings(ollama_host="http://api.openai.com")


def test_settings_accept_localhost():
    """Settings must accept localhost variants."""
    from backend.config.settings import Settings

    s = Settings(ollama_host="http://127.0.0.1:11434")
    assert s.ollama_host == "http://127.0.0.1:11434"
