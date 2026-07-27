"""Stable content hashes for the orchestrator cache keys.

Determinism (Rule 7) depends on these being byte-stable across processes, so
they never rely on Python's per-process ``hash()`` (which is salted).
"""

from __future__ import annotations

import hashlib
from typing import Any

from backend.models.plan import Plan


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def message_hash(message: str) -> str:
    """Normalise and hash a user message (case/space-insensitive)."""
    normalised = " ".join(message.lower().split())
    return _sha(normalised)


def plan_hash(plan: Plan) -> str:
    """Hash a plan by its canonical JSON — the identity used for the cache."""
    return _sha(plan.model_dump_json())


def context_signature(
    pinned_filters: list[dict[str, Any]], pinned_groupings: list[dict[str, Any]]
) -> str:
    """Signature of the active analysis state that changes a plan's meaning.

    Deliberately excludes recent-turn chatter: a fully-specified analysis
    message maps to the same plan regardless of what was said before it, so
    folding chat history into the key would defeat the repeat-turn cache.
    """
    import json

    payload = json.dumps({"f": pinned_filters, "g": pinned_groupings}, sort_keys=True, default=str)
    return _sha(payload)


def turn_cache_key(dataset_id: str, message: str, context_sig: str) -> str:
    """Key for the message->plan cache tier."""
    return f"turn::{dataset_id}::{message_hash(message)}::{context_sig}"


def dashboard_cache_key(content_hash: str, plan_h: str) -> str:
    """Key for the (content_hash + plan_hash) dashboard cache tier."""
    return f"dash::{content_hash}::{plan_h}"
