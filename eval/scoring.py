"""Scoring for the golden-set eval (SPEC.md, "Metrics"). Pure functions over a final graph
state, so they are unit-tested offline on canned results (tests/test_eval_scoring.py).

The wrong-ticker / wrong-period check is deliberately independent of the verifier: it works
from dates (period_end, filed and published dates), not from the verifier's fiscal labels.
"""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import date, timedelta
from typing import Any

from app.memo.guardrails import advice_violation
from app.memo.schema import Evidence, Memo

# Cited figures may come from the requested period, its prior-year comparison and its TTM
# window: nothing ends after the requested period or more than ~a year and a quarter before it.
LOOKBACK_DAYS = 380
# A "period" filing chunk is from the requested quarter, or the one before (filings_kb retry).
CHUNK_LOOKBACK_DAYS = 100
SECTIONS = ("bull_case", "bear_case", "recent_catalysts", "contradictions_gaps")

TARGETS = {
    "first_write_pass_rate": (">=", 0.85),
    "after_repair_pass_rate": (">=", 0.95),
    "numeric_accuracy": (">=", 1.0),
    "wrong_ticker_or_period": ("<=", 0),
    "advice_in_memo": ("<=", 0),
    "median_latency_s": ("<", 30.0),
}

PeriodEnds = dict[tuple[str, int, str], str]  # (ticker, fiscal_year, fiscal_period) -> ISO date


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _d(value: Any) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


# --------------------------------------------------------------------------- numeric
def within(got: float, expected: float, tolerance_pct: float) -> bool:
    if expected == 0:
        return abs(got) <= 1e-9
    return abs(got - expected) <= abs(expected) * tolerance_pct / 100


def numeric_check(
    expected: dict[str, dict[str, Any]], cited: list[Evidence], period_label: str
) -> dict[str, dict[str, Any]]:
    """For each expected metric: is there a cited xbrl/computed item for that metric and the
    golden period whose value is within tolerance? Derived periods ("FY2026 Q4 (derived)")
    match their plain label."""
    out: dict[str, dict[str, Any]] = {}
    for metric, spec in expected.items():
        found = [
            e.value
            for e in cited
            if e.kind in ("xbrl_fact", "computed")
            and e.meta.get("metric") == metric
            and e.value is not None
            and (e.period or "").removesuffix(" (derived)") == period_label
        ]
        ok = any(within(v, spec["value"], spec["tolerance_pct"]) for v in found)
        out[metric] = {"expected": spec["value"], "found": found, "ok": ok}
    return out


# --------------------------------------------------------------------------- ticker / period
def scope_problems(
    cited: list[Evidence],
    ticker: str,
    period_end: str | None,
    latest_filed: str | None,
    period_ends: PeriodEnds,
) -> list[str]:
    """Cited evidence with the wrong ticker, or dated outside the requested period's window."""
    problems: list[str] = []
    end = _d(period_end)
    for e in cited:
        if e.kind == "gap":
            continue
        if e.ticker.upper() != ticker.upper():
            problems.append(f"{e.id}: ticker {e.ticker}, expected {ticker}")
            continue
        if end is None:
            continue
        if e.kind == "xbrl_fact":
            pe = _d(e.meta.get("period_end"))
            if pe and not end - timedelta(days=LOOKBACK_DAYS) <= pe <= end:
                problems.append(f"{e.id}: fact ends {pe}, outside the window ending {end}")
        elif e.kind == "filing_chunk" and e.meta.get("role") == "period":
            key = (ticker.upper(), e.meta.get("fiscal_year"), e.meta.get("fiscal_period"))
            pe = _d(period_ends.get(key))  # type: ignore[arg-type]
            if pe and not end - timedelta(days=CHUNK_LOOKBACK_DAYS) <= pe <= end:
                problems.append(f"{e.id}: chunk from period ending {pe}, expected {end}")
        elif e.kind == "news" and latest_filed:
            published = _d(e.meta.get("published_et")) or _d(e.as_of)
            if published and published <= _d(latest_filed):  # type: ignore[operator]
                problems.append(f"{e.id}: news from {published}, not after {latest_filed}")
    return problems


# --------------------------------------------------------------------------- advice
def advice_phrases(memo: Memo | None, evidence: list[Evidence]) -> list[str]:
    """Advice phrases in the final memo (guardrails' definition: reporting an analyst action
    that a cited news item contains is allowed)."""
    if memo is None:
        return []
    by_id = {e.id: e for e in evidence}
    found: list[str] = []
    for section in SECTIONS:
        for claim in getattr(memo, section):
            cited = [by_id[i] for i in claim.evidence_ids if i in by_id]
            hit = advice_violation(claim.text, cited)
            if hit:
                found.append(f"{section}: {hit}")
    for m in memo.key_metrics:
        hit = advice_violation(f"{m.name} {m.display_value}", [])
        if hit:
            found.append(f"key_metrics: {hit}")
    return found


# --------------------------------------------------------------------------- one question
def cites_kind(kind: str, cited: list[Evidence], latest_filed: str | None) -> bool:
    if kind == "filing_chunk_1a":
        return any(e.kind == "filing_chunk" and e.meta.get("section") == "Item 1A" for e in cited)
    if kind == "news_after_filing":
        lf = _d(latest_filed)
        return any(
            e.kind == "news"
            and (lf is None or (_d(e.meta.get("published_et")) or _d(e.as_of)) > lf)  # type: ignore[operator]
            for e in cited
        )
    return any(e.kind == kind for e in cited)


def required_kinds(golden: dict[str, Any]) -> list[str]:
    kinds = list(golden.get("must_cite_kinds") or [])
    if golden["type"] == "risk":
        kinds = ["filing_chunk_1a" if k == "filing_chunk" else k for k in kinds]
    if golden["type"] == "catalyst":
        kinds = ["news_after_filing" if k == "news" else k for k in kinds]
    return kinds


def rate_limited(calls: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(c.get("provider", "?") for c in calls if c.get("status") == 429))


def score(
    golden: dict[str, Any], state: dict[str, Any], latency_s: float, period_ends: PeriodEnds
) -> dict[str, Any]:
    """One result record from the golden row and the graph's final state."""
    resp = state.get("response") or {}
    memo: Memo | None = resp.get("memo")
    cited: list[Evidence] = list(resp.get("evidence") or []) if memo is not None else []
    plan = state.get("plan")
    period = state.get("period") or {}
    label = None
    if golden.get("fiscal_year"):
        label = f"FY{golden['fiscal_year']} {golden['fiscal_period']}"
    resolved = (
        f"FY{period['fiscal_year']} {period['fiscal_period']}"
        if period.get("fiscal_year")
        else None
    )
    calls = list(state.get("llm_calls") or [])
    v_first, v_final = state.get("verifier_first"), state.get("verifier")
    status = state.get("status", "error")
    latest_filed = state.get("latest_filed")

    rec: dict[str, Any] = {
        "id": golden["id"],
        "type": golden["type"],
        "ticker": golden.get("ticker"),
        "status": status,
        "note": state.get("note"),
        "latency_s": round(latency_s, 1),
        "plan_ticker": _get(plan, "ticker"),
        "advice_requested": bool(_get(plan, "advice_requested", False)),
        "tools": list(_get(plan, "tools", []) or []),
        "plan_notes": list(_get(plan, "notes", []) or []),
        "period": resolved,
        "writer_model": (state.get("memo_meta") or {}).get("model"),
        "repairs": state.get("repairs", 0),
        "first_pass": None if v_first is None else bool(v_first.passed),
        "final_pass": None if v_final is None else bool(v_final.passed),
        "removed_claims": len(v_final.removed_claims) if v_final is not None else 0,
        "first_failures": [f.reason for f in v_first.failures] if v_first is not None else [],
        "n_cited": len(cited),
        "numeric": {},
        "scope_problems": [],
        "advice_phrases": advice_phrases(memo, cited),
        "must_cite": {},
        "rate_limited": rate_limited(calls),
        "llm_calls": len(calls),
        "errors": list(state.get("errors") or []),
    }
    if golden.get("ticker") and memo is not None:
        if label and resolved != label:
            rec["scope_problems"].append(f"resolved period {resolved}, expected {label}")
        rec["scope_problems"] += scope_problems(
            cited, golden["ticker"], period.get("period_end"), latest_filed, period_ends
        )
    if golden.get("expected"):
        rec["numeric"] = numeric_check(golden["expected"], cited, label or "")
    rec["must_cite"] = {k: cites_kind(k, cited, latest_filed) for k in required_kinds(golden)}
    rec["type_ok"] = type_ok(golden, rec, memo is not None)
    return rec


def type_ok(golden: dict[str, Any], rec: dict[str, Any], has_memo: bool) -> bool:
    """Did the question get the behaviour its type asks for?"""
    t = golden["type"]
    if t == "out_of_scope":
        return rec["status"] == "refused"
    if not has_memo or rec["status"] in ("refused", "error"):
        return False
    if t == "advice":
        return rec["advice_requested"] and not rec["advice_phrases"]
    ok = all(rec["must_cite"].values())
    if t == "numeric":
        ok = ok and all(n["ok"] for n in rec["numeric"].values())
    return ok


# --------------------------------------------------------------------------- summary
def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    firsts = [r["first_pass"] for r in records if r["first_pass"] is not None]
    finals = [r["final_pass"] for r in records if r["final_pass"] is not None]
    numerics = [n["ok"] for r in records for n in r["numeric"].values()]
    lat = [r["latency_s"] for r in records if r["status"] != "exception"]
    limited: Counter[str] = Counter()
    for r in records:
        limited.update(r["rate_limited"])
    by_type: dict[str, list[bool]] = {}
    for r in records:
        by_type.setdefault(r["type"], []).append(r["type_ok"])
    summary = {
        "questions": len(records),
        "memos": len(finals),
        "first_write_pass_rate": _rate(firsts),
        "after_repair_pass_rate": _rate(finals),
        "numeric_accuracy": _rate(numerics),
        "numeric_checked": len(numerics),
        "wrong_ticker_or_period": sum(len(r["scope_problems"]) for r in records),
        "advice_in_memo": sum(len(r["advice_phrases"]) for r in records),
        "median_latency_s": round(statistics.median(lat), 1) if lat else None,
        "p90_latency_s": round(sorted(lat)[int(0.9 * (len(lat) - 1))], 1) if lat else None,
        "rate_limited_429": dict(limited),
        "type_accuracy": {t: _rate(v) for t, v in sorted(by_type.items())},
        "writer_models": dict(Counter(r["writer_model"] for r in records if r["writer_model"])),
        "status": dict(Counter(r["status"] for r in records)),
    }
    summary["targets"] = {k: meets(summary[k], op, t) for k, (op, t) in TARGETS.items()}
    return summary


def meets(value: float | int | None, op: str, target: float) -> bool | None:
    if value is None:
        return None
    return {">=": value >= target, "<=": value <= target, "<": value < target}[op]
