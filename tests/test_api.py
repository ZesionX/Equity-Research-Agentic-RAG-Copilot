"""API endpoints, audit rows and cited-evidence narrowing, with the graph's tools and LLMs faked
(the `env` fixture from test_graph_routing)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from app import audit
from app.api import routes
from app.core.config import get_settings
from app.core.db import UPSERT_PERIOD, init_facts_db
from app.graph import nodes
from app.graph.build import build_graph
from app.main import create_app
from app.memo.schema import Claim, Evidence, Memo, MetricLine, QueryPlan
from app.memo.verifier import cited_evidence
from tests.graph_fakes import AS_OF, fake_get_llm
from tests.test_graph_routing import QUESTION, env  # noqa: F401  (fixture)


@pytest.fixture
def settings(monkeypatch, tmp_path):
    s = get_settings()
    monkeypatch.setattr(s, "AUDIT_DB_PATH", tmp_path / "audit.db")
    return s


@pytest.fixture
def client(settings, monkeypatch):
    monkeypatch.setattr(routes, "_graph", build_graph)
    with TestClient(create_app(warm=False)) as c:
        yield c


def drain_workers() -> None:
    """Wait for graph threads still running (a timed-out run) before fakes are undone."""
    ex = routes._executor
    if ex is not None:
        ex.shutdown(wait=True)
        routes._executor = None


# --------------------------------------------------------------------------- cited evidence
def _ev(i: int, kind: str = "xbrl_fact", inputs: tuple[str, ...] = ()) -> Evidence:
    return Evidence(
        id=f"E{i}",
        kind=kind,  # type: ignore[arg-type]
        ticker="NVDA",
        label=f"item {i}",
        display=f"{i}.0%",
        as_of=AS_OF,
        source_name="SEC 10-Q",
        inputs=list(inputs),
    )


def test_cited_evidence_keeps_cited_and_computed_inputs_transitively():
    evidence = [
        _ev(1),
        _ev(2),
        _ev(3),
        _ev(4, "computed", ("E1", "E2")),
        _ev(5, "computed", ("E4", "E9")),  # E9 unknown: ignored
        _ev(6, "market"),
        _ev(7, "gap"),
    ]
    memo = Memo(
        ticker="NVDA",
        question="q",
        key_metrics=[MetricLine(name="m", display_value="5.0%", evidence_id="E5")],
        bull_case=[Claim(text="x", evidence_ids=["E6"])],
        bear_case=[],
        recent_catalysts=[],
        contradictions_gaps=[Claim(text="gap", evidence_ids=["E7", "E42"])],
    )
    assert [e.id for e in cited_evidence(memo, evidence)] == ["E1", "E2", "E4", "E5", "E6", "E7"]


def test_finalize_narrows_evidence_to_the_memo(env):  # noqa: F811
    out = build_graph().invoke({"question": QUESTION, "repairs": 0})
    assert len(out["evidence"]) > 1
    assert [e.id for e in out["response"]["evidence"]] == ["E1"]  # simple_memo cites E1


# --------------------------------------------------------------------------- audit module
def test_summarize_calls_counts_429_per_provider():
    calls = [
        {"role": "planner", "provider": "groq", "model": "a", "fallback": False, "status": 429,
         "error": "RateLimitError", "ms": 10},
        {"role": "planner", "provider": "google_genai", "model": "b", "fallback": True,
         "input_tokens": 100, "output_tokens": 20, "ms": 900},
        {"role": "writer", "provider": "google_genai", "model": "c", "fallback": False,
         "status": 429, "error": "ResourceExhausted", "ms": 5},
    ]  # fmt: skip
    s = audit.summarize_calls(calls)
    assert s["rate_limited"] == {"groq": 1, "google_genai": 1}
    p = s["by_role"]["planner"]
    assert p["calls"] == 2 and p["failed"] == 1 and p["fallback_used"] is True
    assert p["models"] == ["google_genai:b"] and p["input_tokens"] == 100 and p["ms"] == 910
    assert s["by_role"]["writer"]["models"] == []


def test_audit_round_trip(tmp_path):
    path = tmp_path / "a.db"
    plan = QueryPlan(ticker="NVDA", tools=["xbrl"])
    rid = audit.write_row(
        path,
        question="q?",
        status="ok",
        latency_ms=1234,
        plan=plan,
        evidence=[_ev(1)],
        llm_calls=[{"role": "writer", "provider": "p", "model": "m", "input_tokens": 5}],
        created_at=datetime(2026, 12, 11, 9, 30, tzinfo=UTC),
    )
    assert rid == 1 and audit.write_row(path, question="q2", status="error", latency_ms=1) == 2
    row = audit.read_row(path, rid)
    assert row is not None
    assert row["created_at"] == "2026-12-11T09:30:00+00:00" and row["latency_ms"] == 1234
    assert row["plan_json"]["ticker"] == "NVDA" and row["memo_json"] is None
    assert row["evidence_json"][0]["as_of"].startswith("2026-12-09")
    assert row["models_json"]["calls"][0]["input_tokens"] == 5
    assert row["models_json"]["by_role"]["writer"]["models"] == ["p:m"]
    assert audit.read_row(path, 99) is None


# --------------------------------------------------------------------------- /ask
def test_ask_ok_writes_audit_row(env, client):  # noqa: F811
    r = client.post("/ask", json={"question": QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["audit_id"] == 1
    assert body["memo"]["ticker"] == "NVDA"
    assert [e["id"] for e in body["evidence"]] == ["E1"]
    assert body["plan"]["ticker"] == "NVDA" and body["verifier"]["passed"] is True
    assert body["disclaimer"] and body["errors"] == []
    assert {t["node"] for t in body["trace"]} >= {"plan", "grade", "write", "finalize"}

    a = client.get(f"/audit/{body['audit_id']}")
    assert a.status_code == 200
    row = a.json()
    assert row["question"] == QUESTION and row["status"] == "ok"
    assert row["memo_json"]["ticker"] == "NVDA"
    assert [e["id"] for e in row["evidence_json"]] == ["E1"]
    models = row["models_json"]
    roles = {c["role"] for c in models["calls"]}
    assert roles == {"planner", "grader", "writer"}
    assert models["by_role"]["writer"]["models"] == ["fake:fake-writer"]
    assert models["writer"]["model"] == "fake-writer"
    assert row["latency_ms"] >= 0 and models["trace"]


def test_ask_partial_reports_errors(env, client):  # noqa: F811
    from app.tools.common import ToolError

    env["market"].outputs = [ToolError("quote providers down")]
    body = client.post("/ask", json={"question": QUESTION}).json()
    assert body["status"] == "partial" and "market" in body["note"]
    assert any("quote providers down" in e for e in body["errors"])


def test_ask_refused_out_of_scope(env, client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(nodes, "get_llm", fake_get_llm(planner=QueryPlan()))
    body = client.post("/ask", json={"question": "How is the weather today?"}).json()
    assert body["status"] == "refused" and "Supported tickers" in body["note"]
    assert body["memo"] is None and body["evidence"] == []
    assert client.get(f"/audit/{body['audit_id']}").json()["status"] == "refused"


def test_ask_timeout_returns_trace_so_far(env, client, settings, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "ASK_TIMEOUT_S", 0.4)
    env["xbrl"].sleep_s = 1.5
    try:
        body = client.post("/ask", json={"question": QUESTION}).json()
    finally:
        drain_workers()
    assert body["status"] == "error" and "longer than" in body["note"]
    nodes_seen = [t["node"] for t in body["trace"]]
    assert nodes_seen[:2] == ["plan", "resolve_period"] and "finalize" not in nodes_seen
    assert body["plan"]["ticker"] == "NVDA" and body["memo"] is None
    row = client.get(f"/audit/{body['audit_id']}").json()
    assert row["status"] == "error" and row["models_json"]["calls"]


def test_ask_graph_crash_is_an_error_response(client, monkeypatch):
    class Boom:
        def stream(self, *_a, **_k):
            yield {"plan": {"trace": [{"node": "plan", "started": 1.0, "ms": 3, "note": None}]}}
            raise RuntimeError("kaput")

    monkeypatch.setattr(routes, "_graph", lambda: Boom())
    body = client.post("/ask", json={"question": QUESTION}).json()
    assert body["status"] == "error" and [t["node"] for t in body["trace"]] == ["plan"]
    assert any("kaput" in e for e in body["errors"])


@pytest.mark.parametrize("question", ["a", "  b  ", "x" * 1001])
def test_ask_validates_question_length(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_audit_unknown_id_is_404(client):
    assert client.get("/audit/12345").status_code == 404


# --------------------------------------------------------------------------- health / tickers
def test_health(client, monkeypatch):
    monkeypatch.setattr(routes, "qdrant_ok", lambda: True)
    monkeypatch.setattr(routes, "facts_db_ok", lambda: False)
    body = client.get("/health").json()
    assert body["status"] == "degraded" and body["qdrant_ok"] and not body["facts_db_ok"]
    assert body["models"]["planner"]["model"] and body["models"]["writer_chain"]


def test_tickers_latest_period(client, settings, monkeypatch, tmp_path):
    db = tmp_path / "facts.db"
    conn = init_facts_db(db)
    with conn:
        for acc, form, fy, fp, end, filed in [
            ("K1", "10-K", 2026, "FY", "2026-01-25", "2026-02-25"),
            ("Q3", "10-Q", 2027, "Q3", "2026-10-25", "2026-12-09"),
            ("8K", "8-K", None, None, None, "2026-11-17"),
        ]:
            conn.execute(UPSERT_PERIOD, (acc, "NVDA", "1", form, fy, fp, end, filed, "u"))
    conn.close()
    monkeypatch.setattr(settings, "FACTS_DB_PATH", db)
    rows = {r["ticker"]: r for r in client.get("/tickers").json()}
    assert len(rows) == 12 and rows["JPM"]["profile"] == "bank"
    nvda = rows["NVDA"]
    assert nvda["period_label"] == "FY2027 Q3" and nvda["filed_date"] == "2026-12-09"
    assert rows["AAPL"]["period_label"] is None


def test_cors_allows_streamlit_origin(client, settings):
    r = client.options(
        "/ask",
        headers={"Origin": settings.STREAMLIT_ORIGIN, "Access-Control-Request-Method": "POST"},
    )
    assert r.headers.get("access-control-allow-origin") == settings.STREAMLIT_ORIGIN


def test_settings_repr_hides_secrets():
    from app.core.config import Settings

    text = repr(Settings(GROQ_API_KEY="gsk_topsecret", ADMIN_API_KEY="adm_topsecret"))
    assert "topsecret" not in text and "ASK_TIMEOUT_S" in text


# --------------------------------------------------------------------------- admin
def test_admin_ingest_auth_and_validation(client, settings, monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_API_KEY", "change-me")
    assert client.post("/admin/ingest", json={"tickers": ["NVDA"]}).status_code == 403
    monkeypatch.setattr(settings, "ADMIN_API_KEY", "s3cret")
    hdr = {"X-Admin-Key": "s3cret"}
    assert (
        client.post("/admin/ingest", json={"tickers": ["NVDA"]}, headers={"X-Admin-Key": "no"})
    ).status_code == 401
    assert client.post("/admin/ingest", json={"tickers": ["ZZZZ"]}, headers=hdr).status_code == 422

    ran: list[list[str]] = []

    def fake_run(job_id, tickers):
        ran.append(tickers)
        routes.JOBS[job_id]["status"] = "done"
        routes._ingest_lock.release()

    monkeypatch.setattr(routes, "_run_ingest", fake_run)
    r = client.post("/admin/ingest", json={"tickers": ["nvda"]}, headers=hdr)
    assert r.status_code == 200 and ran == [["NVDA"]]
    job = client.get(f"/admin/ingest/{r.json()['job_id']}", headers=hdr).json()
    assert job["status"] == "done"
