"""In-memory conversation, profile and turn store.

Single-user, single-process: state lives in dicts, not a database. Turns get a
stable id on arrival so the provenance endpoint can look one up later.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from backend.config.enums import TurnRole
from backend.models.conversation import Conversation, Turn
from backend.models.profile import DatasetProfile


@dataclass
class DatasetRecord:
    """A registered dataset the user can converse over."""

    dataset_id: str
    name: str
    sheet: str | None
    profile: DatasetProfile


@dataclass
class ConversationStore:
    """Holds conversations, dataset profiles and an id->turn index."""

    _conversations: dict[str, Conversation] = field(default_factory=dict)
    _datasets: dict[str, DatasetRecord] = field(default_factory=dict)
    _turns: dict[str, tuple[str, Turn]] = field(default_factory=dict)

    # --- datasets -----------------------------------------------------
    def put_dataset(self, record: DatasetRecord) -> None:
        self._datasets[record.dataset_id] = record

    def get_dataset(self, dataset_id: str) -> DatasetRecord | None:
        return self._datasets.get(dataset_id)

    def list_datasets(self) -> list[DatasetRecord]:
        return list(self._datasets.values())

    # --- conversations ------------------------------------------------
    def create_conversation(self, dataset_id: str) -> Conversation:
        conv = Conversation(conversation_id=uuid.uuid4().hex, dataset_id=dataset_id)
        self._conversations[conv.conversation_id] = conv
        return conv

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        return self._conversations.get(conversation_id)

    def add_user_turn(self, conversation: Conversation, text: str) -> Turn:
        turn = Turn(role=TurnRole.USER, message=text)
        conversation.add_turn(turn)
        return turn

    def add_assistant_turn(self, conversation: Conversation, turn: Turn) -> str:
        """Index an assistant turn under a fresh id and append it to history."""
        turn_id = uuid.uuid4().hex
        turn.metadata["turn_id"] = turn_id
        conversation.add_turn(turn)
        self._turns[turn_id] = (conversation.conversation_id, turn)
        return turn_id

    def get_turn(self, turn_id: str) -> tuple[str, Turn] | None:
        return self._turns.get(turn_id)
