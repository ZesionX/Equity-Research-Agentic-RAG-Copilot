"""Audit rows in audit.db (SPEC.md, "Logging" and the `audit` DDL).

One row per /ask request. `models_json` holds every LLM call record (role, provider, model,
fallback, attempt, tokens, ms, error, HTTP status), a per-role summary, 429 counts per provider,
the writer's step info, and (not in the SPEC's column list; DECISIONS.md M5) the trace and errors.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_core import to_jsonable_python

from app.core.db import init_audit_db

JSON_COLUMNS = ("plan_json", "evidence_json", "memo_json", "verifier_json", "models_json")


def _json(obj: Any) -> str | None:
    return None if obj is None else json.dumps(to_jsonable_python(obj), ensure_ascii=False)


def summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Per role: call count, successful models, whether a fallback answered, token and ms sums.
    Plus 429 responses per provider (eval metric)."""
    by_role: dict[str, dict[str, Any]] = {}
    rate_limited: dict[str, int] = {}
    for c in calls:
        role = by_role.setdefault(
            c.get("role", "?"),
            {
                "calls": 0,
                "failed": 0,
                "models": [],
                "fallback_used": False,
                "input_tokens": 0,
                "output_tokens": 0,
                "ms": 0,
            },
        )
        role["calls"] += 1
        role["ms"] += c.get("ms") or 0
        role["input_tokens"] += c.get("input_tokens") or 0
        role["output_tokens"] += c.get("output_tokens") or 0
        if c.get("error"):
            role["failed"] += 1
        else:
            model = f"{c.get('provider')}:{c.get('model')}"
            if model not in role["models"]:
                role["models"].append(model)
            role["fallback_used"] |= bool(c.get("fallback"))
        if c.get("status") == 429:
            provider = str(c.get("provider"))
            rate_limited[provider] = rate_limited.get(provider, 0) + 1
    return {"by_role": by_role, "rate_limited": rate_limited}


def write_row(
    path: Path | str,
    *,
    question: str,
    status: str,
    latency_ms: int,
    plan: Any = None,
    evidence: Any = None,
    memo: Any = None,
    verifier: Any = None,
    llm_calls: list[dict[str, Any]] | None = None,
    memo_meta: dict[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
    errors: list[str] | None = None,
    created_at: datetime | None = None,
) -> int:
    """Insert one audit row; returns its id."""
    calls = list(llm_calls or [])
    models = {
        **summarize_calls(calls),
        "writer": memo_meta,
        "calls": calls,
        "trace": list(trace or []),
        "errors": list(errors or []),
    }
    conn = init_audit_db(path)
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO audit (created_at, question, plan_json, evidence_json, memo_json, "
                "verifier_json, models_json, latency_ms, status) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    (created_at or datetime.now(UTC)).isoformat(timespec="seconds"),
                    question,
                    _json(plan),
                    _json(evidence),
                    _json(memo),
                    _json(verifier),
                    _json(models),
                    int(latency_ms),
                    status,
                ),
            )
        return int(cur.lastrowid or 0)
    finally:
        conn.close()


def read_row(path: Path | str, audit_id: int) -> dict[str, Any] | None:
    """The stored row with its JSON columns parsed; None if there is no such id."""
    conn = init_audit_db(path)
    try:
        row = conn.execute("SELECT * FROM audit WHERE id = ?", (audit_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    out = dict(row)
    for col in JSON_COLUMNS:
        if out.get(col) is not None:
            out[col] = json.loads(out[col])
    return out
