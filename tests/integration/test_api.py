"""M5, live: /health, /tickers and an end-to-end NVDA /ask through the HTTP layer, with the audit
row read back. The writer is skipped (test_graph.py already spends a Gemini call on a memo);
this checks the API plumbing, the real planner/grader/tools and the audit's model/token data."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.core.config import get_settings
from app.graph import nodes
from app.graph.build import build_graph
from app.main import create_app

pytestmark = pytest.mark.integration


@nodes.traced("write")
def _no_write(state):
    return {"memo": None, "_note": "skipped in this test"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "AUDIT_DB_PATH", tmp_path / "audit.db")
    monkeypatch.setattr(routes, "_graph", lambda: build_graph({"write": _no_write}))
    with TestClient(create_app(warm=False)) as c:
        yield c


def test_health_and_tickers(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["qdrant_ok"] and h["facts_db_ok"]
    rows = {r["ticker"]: r for r in client.get("/tickers").json()}
    assert len(rows) == 12 and all(r["period_label"] for r in rows.values())


def test_ask_nvda_end_to_end_with_audit(client):
    r = client.post(
        "/ask",
        json={"question": "How did NVDA's gross margin change year over year last quarter?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "partial"), body["errors"]
    assert body["plan"]["ticker"] == "NVDA" and body["evidence"]
    assert {t["node"] for t in body["trace"]} >= {"plan", "xbrl", "grade", "finalize"}

    row = client.get(f"/audit/{body['audit_id']}").json()
    assert row["question"].startswith("How did NVDA") and row["status"] == body["status"]
    calls = row["models_json"]["calls"]
    ok = [c for c in calls if not c.get("error")]
    assert {c["role"] for c in ok} == {"planner", "grader"}
    assert all(c["input_tokens"] and c["output_tokens"] and c["model"] for c in ok)
    assert row["latency_ms"] > 0
