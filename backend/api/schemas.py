"""API request/response DTOs.

Kept separate from the domain models so the wire contract can evolve without
touching the pipeline's Pydantic models.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.models.chart import DashboardSpec


class HealthResponse(BaseModel):
    status: str
    ollama: bool
    model: str
    model_available: bool


class DatasetInfo(BaseModel):
    id: str
    name: str
    sheet: str | None = None
    row_count: int
    column_count: int


class RegisterByPathRequest(BaseModel):
    path: str = Field(min_length=1, description="Server-side path of the file to register")


class DatasetListResponse(BaseModel):
    datasets: list[DatasetInfo]


class ConversationCreateRequest(BaseModel):
    dataset_id: str = Field(min_length=1)


class ConversationInfo(BaseModel):
    conversation_id: str
    dataset_id: str
    dataset_name: str


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)


class TurnView(BaseModel):
    turn_id: str | None = None
    role: str
    message: str
    intent_class: str
    plan_summary: str = ""
    resolved_reference: str | None = None
    dropped_refs: list[dict[str, Any]] = Field(default_factory=list)
    dashboard: DashboardSpec | None = None
    has_provenance: bool = False
    suggestions: list[str] = Field(default_factory=list)
    trace: dict[str, Any] | None = None


class ActiveFilter(BaseModel):
    label: str
    lift_message: str


class TranscriptResponse(BaseModel):
    conversation_id: str
    dataset_id: str
    turns: list[TurnView]
    active_filters: list[ActiveFilter] = Field(default_factory=list)


class NumberProvenance(BaseModel):
    operation: str | None = None
    source_columns: list[str] = Field(default_factory=list)
    aggregations_applied: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    plan_steps: list[dict[str, Any]] = Field(default_factory=list)
    dropped_refs: list[dict[str, Any]] = Field(default_factory=list)


class ProvenanceResponse(BaseModel):
    turn_id: str
    provenance: NumberProvenance
