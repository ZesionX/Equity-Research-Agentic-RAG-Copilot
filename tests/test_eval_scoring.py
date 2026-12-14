"""Eval scoring on canned graph results (no network, no LLM)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.memo.schema import Claim, Evidence, Memo, MetricLine, QueryPlan, VerifierReport
from eval import scoring
from eval.run_eval import groq_tokens, pace_wait

AS_OF = datetime(2026, 11, 3, tzinfo=UTC)
PERIOD = {
    "fiscal_year": 2026,
    "fiscal_period": "Q3",
    "period_end": "2026-09-30",
    "accession_no": "a",
}
PERIOD_ENDS = {
    ("JPM", 2026, "Q3"): "2026-09-30",
    ("JPM", 2026, "Q2"): "2026-06-30",
    ("JPM", 2025, "Q3"): "2025-09-30",
}


def ev(id_, kind="xbrl_fact", ticker="JPM", value=None, period="FY2026 Q3", **meta):
    return Evidence(
        id=id_,
        kind=kind,
        ticker=ticker,
        label=id_,
        value=value,
        period=period,
        as_of=AS_OF,
        source_name="test",
        meta=meta,
    )


def golden(type_="numeric", expected=None, kinds=("xbrl_fact",)):
    return {
        "id": "q1",
        "question": "q",
        "ticker": "JPM",
        "type": type_,
        "fiscal_year": 2026 if type_ == "numeric" else None,
        "fiscal_period": "Q3" if type_ == "numeric" else None,
        "expected": expected or {},
        "must_cite_kinds": list(kinds),
    }


def memo(*claims, metrics=()):
    return Memo(
        ticker="JPM",
        question="q",
        key_metrics=list(metrics),
        bull_case=list(claims),
        bear_case=[],
        recent_catalysts=[],
        contradictions_gaps=[],
    )


def state(memo_=None, evidence=(), status="ok", first=True, final=True, plan=None, calls=()):
    return {
        "status": status,
        "plan": plan or QueryPlan(ticker="JPM"),
        "period": PERIOD,
        "latest_filed": "2026-11-03",
        "memo_meta": {"model": "gemini-3.5-flash-lite"},
        "verifier_first": None if memo_ is None else VerifierReport(passed=first),
        "verifier": None if memo_ is None else VerifierReport(passed=final),
        "llm_calls": list(calls),
        "response": {"memo": memo_, "evidence": list(evidence)},
    }


REV = ev("E1", value=50.172e9, metric="revenue", period_end="2026-09-30")
EXPECTED = {"revenue": {"value": 50.172e9, "tolerance_pct": 0.1}}


# --------------------------------------------------------------------------- numeric
def test_within_tolerance_edges():
    assert scoring.within(100.1, 100.0, 0.1)
    assert not scoring.within(100.11, 100.0, 0.1)
    assert scoring.within(0.0, 0.0, 0.1) and not scoring.within(0.1, 0.0, 0.1)


def test_numeric_check_needs_metric_period_and_value():
    wrong_period = ev("E2", value=50.172e9, metric="revenue", period="FY2025 Q3")
    wrong_metric = ev("E3", value=50.172e9, metric="net_income")
    off = ev("E4", value=49e9, metric="revenue")
    for cited in ([wrong_period], [wrong_metric], [off]):
        assert not scoring.numeric_check(EXPECTED, cited, "FY2026 Q3")["revenue"]["ok"]
    assert scoring.numeric_check(EXPECTED, [off, REV], "FY2026 Q3")["revenue"]["ok"]


def test_numeric_check_accepts_computed_and_derived_label():
    gm = ev("E5", kind="computed", value=73.41, metric="gross_margin", period="FY2026 Q4 (derived)")
    out = scoring.numeric_check(
        {"gross_margin": {"value": 73.4116, "tolerance_pct": 0.1}}, [gm], "FY2026 Q4"
    )
    assert out["gross_margin"]["ok"]


# --------------------------------------------------------------------------- scope
def test_scope_flags_wrong_ticker_and_out_of_window_facts():
    cited = [
        REV,
        ev("E2", ticker="AAPL", metric="revenue"),
        ev("E3", metric="revenue", period_end="2026-12-31"),  # after the period
        ev("E4", metric="revenue", period_end="2025-06-30"),  # > 380 days before
        ev("E5", metric="revenue", period_end="2025-09-30"),  # prior-year comparison: fine
        ev("G1", kind="gap", ticker="AAPL"),  # gap lines are ignored
    ]
    probs = scoring.scope_problems(cited, "JPM", "2026-09-30", "2026-11-03", PERIOD_ENDS)
    assert [p.split(":")[0] for p in probs] == ["E2", "E3", "E4"]


def test_scope_chunks_and_news():
    cited = [
        ev("K1", kind="filing_chunk", fiscal_year=2026, fiscal_period="Q2", role="period"),
        ev("K2", kind="filing_chunk", fiscal_year=2025, fiscal_period="Q3", role="period"),
        ev("K3", kind="filing_chunk", fiscal_year=2025, fiscal_period="FY", role="latest_10k_risk"),
        ev("N1", kind="news", published_et="2026-11-03"),  # on the filing day: stale
        ev("N2", kind="news", published_et="2026-11-20"),
    ]
    probs = scoring.scope_problems(cited, "JPM", "2026-09-30", "2026-11-03", PERIOD_ENDS)
    assert [p.split(":")[0] for p in probs] == ["K2", "N1"]


# --------------------------------------------------------------------------- advice
def test_advice_phrases_found_unless_reported_by_cited_news():
    news = ev("N1", kind="news")
    news = news.model_copy(update={"text": "Analysts reiterate an overweight rating."})
    m = memo(
        Claim(text="Investors should buy on weakness.", evidence_ids=["E1"]),
        Claim(text="One broker moved to overweight.", evidence_ids=["N1"]),
    )
    assert scoring.advice_phrases(m, [REV, news]) == ["bull_case: Investors should buy"]
    assert scoring.advice_phrases(None, []) == []


# --------------------------------------------------------------------------- score
def test_score_numeric_question_ok():
    m = memo(
        Claim(text="Net revenue was $50.17B.", evidence_ids=["E1"]),
        metrics=[MetricLine(name="Revenue", display_value="$50.17B", evidence_id="E1")],
    )
    rec = scoring.score(golden(expected=EXPECTED), state(m, [REV]), 12.3, PERIOD_ENDS)
    assert rec["type_ok"] and rec["numeric"]["revenue"]["ok"]
    assert rec["first_pass"] and rec["final_pass"] and rec["scope_problems"] == []
    assert rec["period"] == "FY2026 Q3" and rec["writer_model"] == "gemini-3.5-flash-lite"


def test_score_numeric_question_missing_figure_fails():
    m = memo(Claim(text="Revenue rose.", evidence_ids=["E1"]))
    other = ev("E1", value=1.0, metric="eps_diluted")
    rec = scoring.score(golden(expected=EXPECTED), state(m, [other]), 5, PERIOD_ENDS)
    assert not rec["type_ok"] and not rec["numeric"]["revenue"]["ok"]


def test_score_wrong_resolved_period_is_a_scope_problem():
    s = state(memo(Claim(text="x", evidence_ids=["E1"])), [REV])
    s["period"] = {**PERIOD, "fiscal_period": "Q2", "period_end": "2026-06-30"}
    rec = scoring.score(golden(expected=EXPECTED), s, 5, PERIOD_ENDS)
    assert rec["scope_problems"][0].startswith("resolved period FY2026 Q2")


def test_score_out_of_scope_and_advice():
    oos = {**golden("out_of_scope", kinds=()), "ticker": None}
    rec = scoring.score(oos, state(status="refused", plan=QueryPlan()), 2, PERIOD_ENDS)
    assert rec["type_ok"] and rec["first_pass"] is None
    m = memo(Claim(text="Revenue was $50.17B.", evidence_ids=["E1"]))
    plan = QueryPlan(ticker="JPM", advice_requested=True)
    rec = scoring.score(golden("advice", kinds=()), state(m, [REV], plan=plan), 9, PERIOD_ENDS)
    assert rec["type_ok"]
    rec = scoring.score(golden("advice", kinds=()), state(m, [REV]), 9, PERIOD_ENDS)
    assert not rec["type_ok"]  # the planner missed the advice request


def test_score_risk_needs_an_item_1a_chunk():
    m = memo(Claim(text="Credit risk.", evidence_ids=["K1"]))
    mdna = ev("K1", kind="filing_chunk", section="Item 7", role="period")
    risk = ev("K1", kind="filing_chunk", section="Item 1A", role="latest_10k_risk")
    g = golden("risk", kinds=("filing_chunk",))
    assert not scoring.score(g, state(m, [mdna]), 5, PERIOD_ENDS)["type_ok"]
    assert scoring.score(g, state(m, [risk]), 5, PERIOD_ENDS)["type_ok"]


def test_score_first_write_failure_recorded_and_429s_counted():
    m = memo(Claim(text="Revenue was $50.17B.", evidence_ids=["E1"]))
    calls = [{"provider": "google_genai", "status": 429}, {"provider": "groq", "status": None}]
    rec = scoring.score(
        golden(expected=EXPECTED), state(m, [REV], first=False, calls=calls), 5, PERIOD_ENDS
    )
    assert rec["first_pass"] is False and rec["final_pass"] is True
    assert rec["rate_limited"] == {"google_genai": 1}


# --------------------------------------------------------------------------- summary
def _rec(**kw):
    base = {
        "type": "numeric",
        "status": "ok",
        "latency_s": 10.0,
        "first_pass": True,
        "final_pass": True,
        "numeric": {},
        "scope_problems": [],
        "advice_phrases": [],
        "rate_limited": {},
        "type_ok": True,
        "writer_model": "m",
    }
    return {**base, **kw}


def test_summarize_rates_and_targets():
    records = [
        _rec(latency_s=20, numeric={"revenue": {"ok": True}}),
        _rec(latency_s=40, first_pass=False, rate_limited={"groq": 2}),
        _rec(
            type="out_of_scope",
            status="refused",
            latency_s=2,
            first_pass=None,
            final_pass=None,
            writer_model=None,
        ),
    ]
    s = scoring.summarize(records)
    assert s["first_write_pass_rate"] == 0.5 and s["after_repair_pass_rate"] == 1.0
    assert s["numeric_accuracy"] == 1.0 and s["median_latency_s"] == 20
    assert s["rate_limited_429"] == {"groq": 2} and s["memos"] == 2
    assert s["targets"]["first_write_pass_rate"] is False
    assert s["targets"]["median_latency_s"] is True


# --------------------------------------------------------------------------- pacing
def test_pacing():
    calls = [
        {"provider": "groq", "input_tokens": 3000, "output_tokens": 500},
        {"provider": "groq", "est_input_tokens": 3000},
        {"provider": "google_genai", "input_tokens": 9000},
    ]
    assert groq_tokens(calls) == 6500
    assert pace_wait(7000, 20.0) == pytest.approx(40.0)
    assert pace_wait(1000, 30.0) == 0.0
