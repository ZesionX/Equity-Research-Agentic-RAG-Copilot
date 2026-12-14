"""Graph nodes (SPEC.md, "Nodes" and "Node behaviour").

M3: plan, resolve_period, the four tool nodes, grade, gap_check, retry_prep, finalize.
M4: compute (recipes), write (writer chain), verify (numeric verifier + guardrails).

Every node is wrapped by `traced`, which appends one {node, started, ms, note} entry to `trace`
(a node passes its note in the `_note` key of its update).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import UTC, date, datetime, timedelta
from functools import wraps
from typing import Any

from app.analytics import recipes
from app.core.config import (
    get_settings,
    load_company_names,
    load_universe,
    not_meaningful,
    writer_chain,
)
from app.core.db import connect
from app.graph import periods as periods_mod
from app.graph.state import TOOL_NODES, GraphState
from app.ingest.facts import load_periods
from app.llm.prompts import GRADER_TEXT_CHARS, GradeResult, grader_messages, planner_messages
from app.llm.router import LLMUnavailable, WriterUnavailable, get_llm, write_memo
from app.memo import verifier
from app.memo.guardrails import ADVICE_NOTE
from app.memo.schema import Claim, Evidence, QueryPlan
from app.tools import common, filings_kb, market, news, xbrl
from app.tools.common import ToolError

log = logging.getLogger(__name__)

DISCLAIMER = "For research and education only. Not investment advice."
NEWS_RETRY_WIDEN_DAYS = 30
GRADER_MAX_INPUT_CHARS = 14_000  # ~3,500 tokens of items, inside the grader's 4,000 budget
KIND_ORDER = {"xbrl_fact": 0, "computed": 1, "market": 2, "filing_chunk": 3, "news": 4, "gap": 5}
VALUATION_METRICS = {"pe_ttm", "ps_ttm", "fcf_yield", "price", "market_cap"}
MARKET_ONLY_METRICS = {"price", "market_cap"}
RISK_INTENTS = {"risk_review", "valuation_vs_risk"}

Node = Callable[[GraphState], dict[str, Any]]


# --------------------------------------------------------------------------- tracing
def traced(name: str) -> Callable[[Node], Node]:
    def deco(fn: Node) -> Node:
        @wraps(fn)
        def node(state: GraphState) -> dict[str, Any]:
            started = time.time()
            t0 = time.perf_counter()
            out = dict(fn(state) or {})
            entry = {
                "node": name,
                "started": round(started, 3),
                "ms": int((time.perf_counter() - t0) * 1000),
                "note": out.pop("_note", None),
            }
            out["trace"] = [entry, *out.get("trace", [])]
            return out

        return node

    return deco


# --------------------------------------------------------------------------- plan
_PERIOD_WORDS = re.compile(
    r"\b(q[1-4]|[1-4]q|quarter|fy|fiscal|(?:19|20)\d\d|annual|full[- ]year)\b|\bfy\s?'?\d",
    re.IGNORECASE,
)
_YEAR_WORDS = re.compile(r"\b(?:19|20)\d\d\b|\bfy\s?'?\d{2,4}\b", re.IGNORECASE)
_ADVICE_WORDS = re.compile(
    r"\b(should (i|we) (buy|sell|hold|invest|short|add|trim)|buy or sell|sell or hold|"
    r"buy, sell|worth buying|good (buy|investment)|price target|is it a buy)\b",
    re.IGNORECASE,
)


def _find_company(question: str) -> str | None:
    """A universe ticker named in the question by ticker (case-sensitive) or company name."""
    universe = load_universe()
    for t in universe:
        if re.search(rf"(?<![A-Za-z])\$?{re.escape(t)}\b", question):
            return t
    for t, names in load_company_names().items():
        if any(re.search(rf"\b{re.escape(n)}\b", question, re.IGNORECASE) for n in names):
            return t
    return None


def scope_check(plan: QueryPlan, question: str) -> QueryPlan:
    """Plain-code checks after the planner LLM (SPEC.md: the LLM never decides scope)."""
    universe = load_universe()
    notes = list(plan.notes)
    upd: dict[str, Any] = {"refusal_reason": None}

    ticker = (plan.ticker or "").strip().upper().lstrip("$") or None
    named = _find_company(question)
    if ticker not in universe and named:
        ticker = named  # e.g. the LLM wrote GOOG for "Alphabet"
    upd["ticker"] = ticker
    supported = ", ".join(sorted(universe))
    if ticker is None:
        upd["refusal_reason"] = (
            "The question does not name a listed company this app covers. "
            f"Supported tickers: {supported}."
        )
    elif ticker not in universe:
        upd["refusal_reason"] = (
            f"{ticker} is not in the supported universe. Supported tickers: {supported}."
        )

    # The planner invents periods when none is named (CLAUDE.md M3 note): code has the last word.
    fy, fp = plan.fiscal_year, plan.fiscal_period
    if (fy is not None or fp is not None) and not _PERIOD_WORDS.search(question):
        notes.append("Planner proposed a period the question does not name; ignored it.")
        fy = fp = None
    elif fy is not None and not _YEAR_WORDS.search(question):
        notes.append(f"Question names no year; ignored the planner's year {fy}.")
        fy = None
    if fy is not None and fp is None:
        fp = "FY"
    upd["fiscal_year"], upd["fiscal_period"] = fy, fp

    advice = plan.advice_requested or bool(_ADVICE_WORDS.search(question))
    upd["advice_requested"] = advice
    if advice and ADVICE_NOTE not in notes:
        notes.append(ADVICE_NOTE)

    metrics = list(dict.fromkeys(plan.metrics))
    tools = [t for t in dict.fromkeys(plan.tools) if t in TOOL_NODES] or list(TOOL_NODES)
    added = []
    if VALUATION_METRICS & set(metrics) and "market" not in tools:
        added.append("market")
    if set(metrics) - MARKET_ONLY_METRICS and "xbrl" not in tools:
        added.append("xbrl")
    if plan.intent in RISK_INTENTS and "filings_kb" not in tools:
        added.append("filings_kb")
    if added:
        tools += added
        notes.append(f"Added tools the plan needs: {', '.join(added)}.")
    upd.update(metrics=metrics, tools=[t for t in TOOL_NODES if t in tools], notes=notes)
    return plan.model_copy(update=upd)


@traced("plan")
def plan_node(state: GraphState) -> dict[str, Any]:
    question = state["question"]
    try:
        raw, calls = get_llm("planner", QueryPlan).invoke(planner_messages(question))
    except LLMUnavailable as e:
        return {
            "plan": None,
            "fatal": "The planner models are unavailable; please retry shortly.",
            "errors": [f"plan: {e}"],
            "llm_calls": e.calls,
            "_note": "planner unavailable",
        }
    plan = scope_check(raw, question)  # type: ignore[arg-type]
    note = (
        f"refused: {plan.refusal_reason}"
        if plan.refusal_reason
        else f"{plan.ticker} {plan.intent}, tools={','.join(plan.tools)}"
    )
    return {"plan": plan, "llm_calls": calls, "_note": note}


# --------------------------------------------------------------------------- resolve_period
@traced("resolve_period")
def resolve_period_node(state: GraphState) -> dict[str, Any]:
    plan = state["plan"]
    assert plan is not None and plan.ticker
    # A period written in the question beats the planner's reading of it (the planner
    # sometimes drops or shifts it; DECISIONS.md M6).
    pre: list[str] = []
    explicit = periods_mod.explicit_period(state["question"])
    if explicit and explicit != (plan.fiscal_year, plan.fiscal_period):
        pre.append(
            f"Period taken from the question text ({explicit[0]} {explicit[1]}); the planner "
            f"read {plan.fiscal_year} {plan.fiscal_period}."
        )
        plan = plan.model_copy(update={"fiscal_year": explicit[0], "fiscal_period": explicit[1]})
    conn = connect(get_settings().FACTS_DB_PATH, read_only=True)
    try:
        rows = load_periods(conn, plan.ticker)
        hit, notes = periods_mod.resolve(
            rows, plan.fiscal_year, plan.fiscal_period, state["question"]
        )
        notes = [*notes, *pre]
        filed = common.latest_filed(conn, plan.ticker).isoformat() if hit else None
    except ToolError as e:
        hit, notes, filed = None, [str(e)], None
    finally:
        conn.close()
    new_plan = plan.model_copy(update={"notes": [*plan.notes, *notes]})
    if hit is None or filed is None:
        return {
            "plan": new_plan,
            "fatal": f"No filing periods are available for {plan.ticker}.",
            "errors": [f"resolve_period: {notes[0]}"],
            "_note": notes[0],
        }
    return {
        "plan": new_plan,
        "period": hit.resolved(),
        "latest_filed": filed,
        "news_since": filed,
        "_note": notes[0],
    }


# --------------------------------------------------------------------------- tool nodes
# Shared pool: a timed-out tool keeps running in its worker thread (Python cannot kill it), and
# the request moves on without waiting for it.
_TOOL_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tool")


def run_tool(name: str, fn: Callable[[], list[Evidence]], timeout_s: float):
    """(evidence, error). Never raises (hard rule 5)."""
    fut = _TOOL_POOL.submit(fn)
    try:
        return list(fut.result(timeout=timeout_s)), None
    except FuturesTimeout:
        fut.cancel()
        return [], f"{name}: timed out after {timeout_s:g} s"
    except ToolError as e:
        return [], f"{name}: {e}"
    except Exception as e:  # any other failure is a tool error too
        log.exception("tool %s failed", name)
        return [], f"{name}: {type(e).__name__}: {e}"


def _retry_inputs(state: GraphState, name: str) -> dict[str, Any] | None:
    if name not in (state.get("retried_tools") or []):
        return None
    return (state.get("retry_inputs") or {}).get(name, {})


def _call_filings_kb(state: GraphState) -> list[Evidence]:
    plan, period = state["plan"], state.get("period")
    assert plan is not None
    inputs = _retry_inputs(state, "filings_kb")
    if inputs is None:
        return filings_kb.search(plan, period)
    broad = plan.model_copy(update={"kb_sections": []})
    out = filings_kb.search(broad, period)
    prev = inputs.get("previous_period")
    if prev:
        # One query and no 10-K risk pass for the extra period: keeps the retry inside the timeout.
        q = plan.kb_queries[:1] or [
            filings_kb.DEFAULT_QUERIES.get(plan.intent, filings_kb.DEFAULT_QUERIES["general"])
        ]
        extra = filings_kb.search(
            broad.model_copy(update={"kb_queries": q, "intent": "general"}), prev
        )
        for ev in extra:
            ev.meta["role"] = "previous_period"
        out += extra
    return out


def _call_xbrl(state: GraphState) -> list[Evidence]:
    return xbrl.get_facts(state["plan"], state.get("period"))  # type: ignore[arg-type]


def _call_market(state: GraphState) -> list[Evidence]:
    plan = state["plan"]
    assert plan is not None and plan.ticker
    return market.get_snapshot(plan.ticker)


def _call_news(state: GraphState) -> list[Evidence]:
    since = state.get("news_since") or state["latest_filed"]
    return news.get_news(state["plan"], date.fromisoformat(since))  # type: ignore[arg-type]


TOOL_CALLS: dict[str, Callable[[GraphState], list[Evidence]]] = {
    "filings_kb": _call_filings_kb,
    "xbrl": _call_xbrl,
    "market": _call_market,
    "news": _call_news,
}


def make_tool_node(name: str) -> Node:
    @traced(name)
    def node(state: GraphState) -> dict[str, Any]:
        retry = name in (state.get("retried_tools") or [])
        evs, err = run_tool(name, lambda: TOOL_CALLS[name](state), get_settings().TOOL_TIMEOUT_S)
        tag = " (retry)" if retry else ""
        if err:
            return {
                "raw_evidence": [],
                "errors": [err],
                "failed_tools": [name],
                "_note": f"failed{tag}: {err}",
            }
        return {"raw_evidence": evs, "_note": f"{len(evs)} items{tag}"}

    node.__name__ = f"{name}_node"
    return node


# --------------------------------------------------------------------------- grade
def _allowed_labels(fiscal_year: int, fiscal_period: str) -> set[tuple[int, str]]:
    """Stored fiscal labels that belong to a requested period (Q4 lives under FY / Q3 YTD)."""
    if fiscal_period == "Q4":
        return {(fiscal_year, "FY"), (fiscal_year, "Q3")}
    return {(fiscal_year, fiscal_period)}


def period_ok(ev: Evidence, period: dict, prev: dict | None = None) -> bool:
    """SPEC.md grade: xbrl facts and filing chunks must be from the requested period, except
    the prior-year comparison, TTM quarters, the latest 10-K risk section and (on retry) the
    previous quarter's chunks."""
    fy, fp = int(period["fiscal_year"]), str(period["fiscal_period"])
    m = ev.meta
    if ev.kind == "xbrl_fact":
        label = (m.get("fiscal_year"), m.get("fiscal_period"))
        roles = set(m.get("roles") or [])
        return (
            "ttm" in roles
            or ("current" in roles and label in _allowed_labels(fy, fp))
            or ("prior_year" in roles and label in _allowed_labels(fy - 1, fp))
        )
    if ev.kind == "filing_chunk":
        role = m.get("role")
        if role == "latest_10k_risk":
            return True
        target = prev if role == "previous_period" else period
        if not target:
            return False
        tfp = "FY" if target["fiscal_period"] == "Q4" else target["fiscal_period"]
        return (m.get("fiscal_year"), m.get("fiscal_period")) == (target["fiscal_year"], tfp)
    return True


def evidence_key(ev: Evidence) -> tuple:
    m = ev.meta
    if ev.kind == "xbrl_fact":
        return ("x", m.get("concept"), m.get("basis"), m.get("period_start"), m.get("period_end"))
    if ev.kind == "filing_chunk":
        return ("k", m.get("point_id") or ev.label + (ev.text or "")[:80])
    if ev.kind == "news":
        return ("n", ev.citation_url or ev.label.lower())
    return (ev.kind[0], ev.label)


def code_checks(
    items: list[Evidence], ticker: str, period: dict, news_since: str, prev: dict | None
) -> tuple[list[Evidence], dict[str, int]]:
    since = date.fromisoformat(news_since)
    kept, dropped = [], {"ticker": 0, "period": 0, "news_date": 0}
    for ev in items:
        if ev.ticker.upper() != ticker:
            dropped["ticker"] += 1
        elif not period_ok(ev, period, prev):
            dropped["period"] += 1
        elif ev.kind == "news" and news.et_date(ev.as_of) <= since:
            dropped["news_date"] += 1
        else:
            kept.append(ev)
    return kept, dropped


def llm_relevance(
    question: str, ticker: str, items: list[Evidence]
) -> tuple[set[int], list[dict], str | None]:
    """Indexes (into `items`) the grader marks irrelevant, the call records, and an error.
    Items past the input budget are not judged (kept). Missing verdicts count as relevant."""
    if not items:
        return set(), [], None
    batch, used = [], 0
    for i, ev in enumerate(items):
        cost = min(len(ev.text or ev.label), GRADER_TEXT_CHARS) + 40
        if used + cost > GRADER_MAX_INPUT_CHARS:
            break
        batch.append((f"i{i + 1}", ev.kind, ev.text or ev.label))
        used += cost
    try:
        res, calls = get_llm("grader", GradeResult).invoke(grader_messages(question, ticker, batch))
    except LLMUnavailable as e:
        return set(), e.calls, f"grade: grader unavailable, kept all items ({e})"
    drop = set()
    for v in res.items:  # type: ignore[attr-defined]
        if not v.relevant and re.fullmatch(r"i\d+", v.id):
            idx = int(v.id[1:]) - 1
            if 0 <= idx < len(batch):
                drop.add(idx)
    return drop, calls, None


def _metric_covered(metric: str, evidence: list[Evidence]) -> bool:
    _shape, bases = xbrl.METRIC_INPUTS[metric]
    wanted = set(bases) | ({"cost_of_revenue"} if "gross_profit" in bases else set())
    return any(e.kind == "xbrl_fact" and e.meta.get("metric") in wanted for e in evidence)


def missing_tools(plan: QueryPlan, evidence: list[Evidence]) -> dict[str, str]:
    """Tools in the plan whose required output is empty after grading -> why."""
    kinds = {e.kind for e in evidence}
    out: dict[str, str] = {}
    for tool in plan.tools:
        if tool == "filings_kb" and "filing_chunk" not in kinds:
            out[tool] = "no relevant filing text for the period"
        elif tool == "market" and "market" not in kinds:
            out[tool] = "no market data"
        elif tool == "news" and "news" not in kinds:
            out[tool] = "no news since the latest filing"
        elif tool == "xbrl":
            skip = not_meaningful(load_universe().get(plan.ticker or "", "standard"))
            wanted = [
                m
                for m in (plan.metrics or list(xbrl.DEFAULT_METRICS))
                if m not in skip and xbrl.METRIC_INPUTS[m][0] != "market"
            ]
            lacking = [m for m in wanted if not _metric_covered(m, evidence)]
            if lacking:
                out[tool] = f"no reported figures for {', '.join(lacking)}"
    return out


@traced("grade")
def grade_node(state: GraphState) -> dict[str, Any]:
    plan, period = state["plan"], state["period"]
    assert plan is not None and plan.ticker
    raw = state.get("raw_evidence") or []
    seen = state.get("raw_seen", 0)
    existing = list(state.get("evidence") or [])
    prev = (_retry_inputs(state, "filings_kb") or {}).get("previous_period")

    kept, dropped = code_checks(
        raw[seen:], plan.ticker, period, state.get("news_since") or state["latest_filed"], prev
    )
    keys = {evidence_key(e) for e in existing}
    fresh = []
    for ev in kept:
        k = evidence_key(ev)
        if k not in keys:
            keys.add(k)
            fresh.append(ev)
    dup = len(kept) - len(fresh)

    judged = [e for e in fresh if e.kind in ("filing_chunk", "news")]
    drop_idx, calls, err = llm_relevance(state["question"], plan.ticker, judged)
    irrelevant = {id(judged[i]) for i in drop_idx}
    fresh = [e for e in fresh if id(e) not in irrelevant]

    fresh.sort(key=lambda e: KIND_ORDER.get(e.kind, 9))  # stable: tool order within a kind
    n = len(existing)
    for i, ev in enumerate(fresh, start=n + 1):
        existing.append(ev.model_copy(update={"id": f"E{i}", "meta": {**ev.meta, "tmp_id": ev.id}}))

    gaps = [f"{t}: {why}" for t, why in missing_tools(plan, existing).items()]
    note = (
        f"{len(raw) - seen} new, kept {len(fresh)}; dropped ticker={dropped['ticker']} "
        f"period={dropped['period']} news_date={dropped['news_date']} dup={dup} "
        f"irrelevant={len(irrelevant)}; total {len(existing)}"
    )
    out: dict[str, Any] = {
        "evidence": existing,
        "raw_seen": len(raw),
        "gaps": gaps,
        "llm_calls": calls,
        "_note": note,
    }
    if err:
        out["errors"] = [err]
    return out


# --------------------------------------------------------------------------- gap check / retry
@traced("gap_check")
def gap_check_node(state: GraphState) -> dict[str, Any]:
    missing = missing_tools(state["plan"], state.get("evidence") or [])  # type: ignore[arg-type]
    if not missing:
        return {"_note": "no gaps"}
    action = "already retried" if state.get("retried_tools") else "retry"
    return {"_note": f"missing {', '.join(missing)} ({action})"}


@traced("retry_prep")
def retry_prep_node(state: GraphState) -> dict[str, Any]:
    plan = state["plan"]
    assert plan is not None and plan.ticker
    missing = list(missing_tools(plan, state.get("evidence") or []))
    inputs: dict[str, dict[str, Any]] = {}
    out: dict[str, Any] = {}
    if "filings_kb" in missing:
        conn = connect(get_settings().FACTS_DB_PATH, read_only=True)
        try:
            prev = periods_mod.previous_quarter(
                load_periods(conn, plan.ticker), state["period"]["period_end"]
            )
        finally:
            conn.close()
        inputs["filings_kb"] = {
            "drop_sections": True,
            "previous_period": prev.resolved() if prev else None,
        }
    if "news" in missing:
        since = date.fromisoformat(state["latest_filed"]) - timedelta(days=NEWS_RETRY_WIDEN_DAYS)
        inputs["news"] = {"since": since.isoformat()}
        out["news_since"] = since.isoformat()
    out.update(
        retried_tools=missing,
        retry_inputs=inputs,
        _note=f"retrying {', '.join(missing)} with broadened inputs",
    )
    return out


# --------------------------------------------------------------------------- compute
@traced("compute")
def compute_node(state: GraphState) -> dict[str, Any]:
    """Recipes over the graded evidence; computed items and gap items continue the E-numbering.
    Gap lines (grade's missing-tool lines + the recipes') become `gap` evidence the writer cites."""
    plan, period = state["plan"], state["period"]
    assert plan is not None and plan.ticker
    base = [e for e in state.get("evidence") or [] if e.kind not in ("computed", "gap")]
    profile = load_universe().get(plan.ticker, "standard")
    res = recipes.run(plan, period, base, skip=not_meaningful(profile), profile=profile)
    gaps = list(dict.fromkeys([*(state.get("gaps") or []), *res.gaps]))
    items = base + res.computed
    items += recipes.gap_evidence(gaps, plan.ticker, len(items) + 1)
    note = f"{len(res.computed)} computed, {len(res.gaps)} recipe gaps, {len(gaps)} gap items"
    return {"evidence": items, "gaps": gaps, "_note": note}


# --------------------------------------------------------------------------- write / verify
def _period_label(state: GraphState) -> str:
    p = common.as_fiscal_period(state["period"])
    assert p is not None
    return p.label


@traced("write")
def write_node(state: GraphState) -> dict[str, Any]:
    plan = state["plan"]
    assert plan is not None and plan.ticker
    repairs = state.get("repairs", 0)
    v = state.get("verifier")
    repairing = v is not None and not v.passed
    if repairing:
        repairs += 1  # this pass is a repair
    previous = state.get("memo") if repairing else None
    try:
        memo, meta = write_memo(
            state["question"],
            plan.ticker,
            _period_label(state),
            state.get("evidence") or [],
            previous=previous,
            repair_notes=v.failures if repairing and v is not None else None,
            chain=writer_chain(state.get("writer")),
        )
    except WriterUnavailable as e:
        out: dict[str, Any] = {"repairs": repairs, "llm_calls": e.calls, "errors": [str(e)]}
        if previous is not None:  # keep the first memo; verify removes its failing claims
            return {**out, "_note": "repair failed: writer unavailable, keeping first memo"}
        return {**out, "memo": None, "fatal": "The memo writer is unavailable.", "_note": str(e)}
    memo = memo.model_copy(update={"ticker": plan.ticker, "question": state["question"]})
    memo_meta = {k: meta[k] for k in ("model", "partial", "skipped", "trim")}
    note = f"{meta['model']}{' (repair)' if repairing else ''}; trim {meta['trim']}"
    return {
        "memo": memo,
        "memo_meta": memo_meta,
        "repairs": repairs,
        "llm_calls": meta["calls"],
        "_note": note,
    }


def _stale_line(items: list[Evidence]) -> Claim:
    when = min(e.as_of for e in items).astimezone(UTC).strftime("%Y-%m-%d")
    return Claim(
        text=f"Market data was last quoted on {when} and may be stale.",
        evidence_ids=[e.id for e in items],
    )


@traced("verify")
def verify_node(state: GraphState) -> dict[str, Any]:
    """Check the memo. On the last pass (passed, or no repairs left): remove failing claims
    with one gap line, and add a gap line for stale market data."""
    memo = state.get("memo")
    if memo is None:
        return {"verifier": None, "_note": "no memo"}
    evidence = list(state.get("evidence") or [])
    report = verifier.verify(memo, evidence, state["period"])
    note = f"{'passed' if report.passed else f'{len(report.failures)} failures'}"
    first: dict[str, Any] = {} if state.get("verifier_first") else {"verifier_first": report}
    if not report.passed and state.get("repairs", 0) < get_settings().MAX_REPAIRS:
        return {"verifier": report, **first, "_note": f"{note}; repair"}
    out: dict[str, Any] = {"verifier": report, **first}
    if not report.passed:
        gap = recipes.gap_evidence([verifier.REMOVED_LINE], memo.ticker, len(evidence) + 1)
        memo, removed = verifier.remove_failing(memo, report, gap[0].id)
        evidence += gap
        out["evidence"] = evidence
        out["verifier"] = report.model_copy(update={"removed_claims": removed})
        note += f"; removed {len(removed)}"
    stale = verifier.stale_market(memo, evidence, datetime.now(UTC))
    if stale:
        memo = memo.model_copy(
            update={"contradictions_gaps": [*memo.contradictions_gaps, _stale_line(stale)]}
        )
        note += f"; stale market data {[e.id for e in stale]}"
    out["memo"] = memo
    out["_note"] = note
    return out


# --------------------------------------------------------------------------- finalize
def decide_status(state: GraphState) -> tuple[str, str | None]:
    plan = state.get("plan")
    notes: list[str] = []
    if state.get("fatal"):
        return "error", state["fatal"]
    if plan is not None and plan.refusal_reason:
        return "refused", plan.refusal_reason
    failed = sorted(set(state.get("failed_tools") or []))
    v = state.get("verifier")
    removed = bool(v and v.removed_claims)
    writer_partial = bool((state.get("memo_meta") or {}).get("partial"))
    if plan is not None and plan.advice_requested:
        notes.append(ADVICE_NOTE)
    if failed:
        notes.append(
            f"Some data sources failed ({', '.join(failed)}); the answer may be incomplete."
        )
    if removed:
        notes.append("Claims that failed number verification were removed.")
    if writer_partial:
        notes.append("Written with reduced evidence because the primary models were rate-limited.")
    status = "partial" if failed or removed or writer_partial else "ok"
    return status, " ".join(notes) or None


@traced("finalize")
def finalize_node(state: GraphState) -> dict[str, Any]:
    status, note = decide_status(state)
    memo = state.get("memo")
    evidence = state.get("evidence") or []
    response = {
        "status": status,
        "note": note,
        "memo": memo,
        # Only what the memo cites (plus computed inputs); with no memo, all graded evidence.
        "evidence": verifier.cited_evidence(memo, evidence) if memo is not None else evidence,
        "plan": state.get("plan"),
        "verifier": state.get("verifier"),
        "trace": list(state.get("trace") or []),
        "errors": list(state.get("errors") or []),
        "llm_calls": list(state.get("llm_calls") or []),
        "disclaimer": DISCLAIMER,
    }
    return {"status": status, "note": note, "response": response, "_note": status}


NODES: dict[str, Node] = {
    "plan": plan_node,
    "resolve_period": resolve_period_node,
    **{t: make_tool_node(t) for t in TOOL_NODES},
    "grade": grade_node,
    "gap_check": gap_check_node,
    "retry_prep": retry_prep_node,
    "compute": compute_node,
    "write": write_node,
    "verify": verify_node,
    "finalize": finalize_node,
}
