"""End-to-end API tests over the real app with a FakeLLMClient.

Covers: a 15-turn scripted conversation with per-turn call budgets, an
identical-repeat cache hit at 0 calls, SSE event ordering, structured 4xx on
bad input, provenance, and the import-graph rule (api/ imports no stage).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from backend.cache.memory_cache import InMemoryCache
from backend.config.settings import Settings
from backend.main import create_app
from backend.services.container import build_services
from tests.conftest import FakeLLMClient

_API_DIR = Path(__file__).resolve().parent.parent / "backend" / "api"
_FORBIDDEN_STAGE_IMPORTS = (
    "backend.planner",
    "backend.validator",
    "backend.executor",
    "backend.charts",
    "backend.summarizer",
    "backend.profiler",
    "backend.guard",
    "backend.operations",
)


class ApiFakeLLM(FakeLLMClient):
    """FakeLLMClient plus the health() the OllamaClient exposes."""

    async def health(self) -> bool:
        return True


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event = "message"
        data = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = line[len("data:") :].strip()
        events.append((event, json.loads(data)))
    return events


def _send(client: TestClient, conv_id: str, text: str) -> list[tuple[str, dict]]:
    resp = client.post(f"/api/conversations/{conv_id}/messages", json={"text": text})
    assert resp.status_code == 200
    return _parse_sse(resp.text)


@pytest.fixture
def client(tmp_path: Path, sample_df: pl.DataFrame) -> TestClient:
    settings = Settings(dataset_dir=tmp_path / "datasets", cache_dir=tmp_path / "cache")
    llm = ApiFakeLLM()
    services = build_services(settings=settings, cache=InMemoryCache(), llm=llm)
    app = create_app(services)
    app.state.fake_llm = llm  # surfaced for budget assertions
    csv = tmp_path / "sales.csv"
    sample_df.write_csv(csv)
    with TestClient(app) as c:
        c._csv_path = csv  # type: ignore[attr-defined]
        yield c


@pytest.fixture
def registered(client: TestClient) -> tuple[TestClient, str, str]:
    csv: Path = client._csv_path  # type: ignore[attr-defined]
    resp = client.post(
        "/api/datasets",
        files={"file": ("sales.csv", csv.read_bytes(), "text/csv")},
    )
    assert resp.status_code == 201, resp.text
    dataset_id = resp.json()["datasets"][0]["id"]
    conv = client.post("/api/conversations", json={"dataset_id": dataset_id})
    assert conv.status_code == 201
    return client, dataset_id, conv.json()["conversation_id"]


def test_health_reports_model_status(client: TestClient):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_available"] is True


def test_scripted_conversation_holds_budgets_and_caches(registered):
    client, _, conv_id = registered
    fake = client.app.state.fake_llm

    # (message, category, is_repeat_of_a_prior_message)
    script = [
        ("compare revenue by region", "analysis", False),
        ("what columns are in the dataset?", "meta", False),
        ("hello", "chitchat", False),
        ("what is the average revenue", "analysis", False),
        ("compare revenue by region", "analysis", True),  # identical repeat -> cache
        ("write me a poem", "oos", False),
        ("how did you calculate that?", "meta", False),
        ("sum of revenue by product", "analysis", False),
        ("what can you do?", "meta", False),
        ("what is the average revenue", "analysis", True),  # repeat -> cache
        ("hey there", "chitchat", False),
        ("top 5 products by revenue", "analysis", False),
        ("median revenue", "analysis", False),
        ("show revenue by region", "analysis", False),
        ("compare revenue by region", "analysis", True),  # repeat -> cache
    ]
    assert len(script) == 15

    for message, category, is_repeat in script:
        events = _send(client, conv_id, message)
        kinds = [e for e, _ in events]
        calls = fake.get_call_count()

        # Ordering: any stage events precede reply; reply precedes charts;
        # charts precede trace.
        assert "reply" in kinds and "charts" in kinds and "trace" in kinds
        first_reply = kinds.index("reply")
        assert all(kinds.index(k) < first_reply for k in kinds if k == "stage")
        assert kinds.index("charts") > first_reply
        assert kinds.index("trace") > kinds.index("charts")

        if category in ("meta", "chitchat", "oos"):
            assert calls == 0, f"{category!r} turn must be free, spent {calls}"
        elif is_repeat:
            assert calls == 0, f"identical repeat must hit cache, spent {calls}"
            trace = next(d for e, d in events if e == "trace")
            assert trace.get("cache_hit") is True
        else:
            assert calls <= 2, f"analysis turn exceeded budget: {calls}"


def test_analysis_turn_streams_a_dashboard(registered):
    client, _, conv_id = registered
    events = _send(client, conv_id, "compare revenue by region")
    charts = next(d for e, d in events if e == "charts")
    assert charts["dashboard"] is not None
    assert charts["dashboard"]["charts"], "an analysis turn must carry a chart"


def test_provenance_after_analysis(registered):
    client, _, conv_id = registered
    events = _send(client, conv_id, "compare revenue by region")
    turn_id = next(d for e, d in events if e == "done")["turn_id"]

    resp = client.get(f"/api/turns/{turn_id}/provenance")
    assert resp.status_code == 200
    prov = resp.json()["provenance"]
    assert prov["operation"]
    assert prov["source_columns"]


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.post("/api/conversations/does-not-exist/messages", json={"text": "hi"}),
        lambda c: c.get("/api/conversations/nope"),
        lambda c: c.get("/api/datasets/nope/profile"),
        lambda c: c.post("/api/conversations", json={"dataset_id": "unregistered"}),
    ],
)
def test_missing_resources_return_structured_404(registered, call):
    client, _, _ = registered
    resp = call(client)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


def test_empty_message_is_structured_422(registered):
    client, _, conv_id = registered
    resp = client.post(f"/api/conversations/{conv_id}/messages", json={"text": ""})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "validation_error"


def test_unsupported_upload_is_415(client: TestClient):
    resp = client.post(
        "/api/datasets",
        files={"file": ("malware.exe", b"MZ\x00\x00", "application/octet-stream")},
    )
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "unsupported_media_type"


def test_api_layer_imports_no_stage_directly():
    offenders: list[str] = []
    for py in _API_DIR.glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if any(name.startswith(stage) for stage in _FORBIDDEN_STAGE_IMPORTS):
                    offenders.append(f"{py.name}: {name}")
    assert not offenders, f"api/ must not import stages directly: {offenders}"
