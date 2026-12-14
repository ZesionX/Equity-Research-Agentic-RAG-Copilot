"""Graph routing with tools and LLMs stubbed (SPEC.md, "Unit tests": retry at most once, repair
at most once, a failing tool yields `partial`)."""

from __future__ import annotations

import time

import pytest

from app.core.config import get_settings
from app.graph import nodes
from app.graph.build import build_graph
from app.llm.router import LLMUnavailable, WriterUnavailable
from app.memo.schema import Claim, QueryPlan, VerifierFailure, VerifierReport
from app.tools.common import ToolError
from tests.graph_fakes import (
    CountingTool,
    FakeWriter,
    fake_get_llm,
    kb_ev,
    market_ev,
    news_ev,
    simple_memo,
    xbrl_ev,
)

QUESTION = "Does NVDA's valuation look stretched given the risks?"


class _Conn:
    def close(self):
        pass


@pytest.fixture
def env(monkeypatch, nvda_periods):
    """Stub the DB, the LLMs and all four tools; returns the tools for scripting."""
    monkeypatch.setattr(nodes, "connect", lambda *a, **k: _Conn())
    monkeypatch.setattr(nodes, "load_periods", lambda _c, _t: nvda_periods)
    monkeypatch.setattr(
        nodes.common,
        "latest_filed",
        lambda _c, _t: max(r.filed_date for r in nvda_periods if r.form.startswith("10-")),
    )
    monkeypatch.setattr(nodes, "get_llm", fake_get_llm())
    monkeypatch.setattr(nodes, "write_memo", FakeWriter())
    tools = {
        "filings_kb": CountingTool([kb_ev(1), kb_ev(2)], sleep_s=0.3),
        "xbrl": CountingTool([xbrl_ev(1), xbrl_ev(2, fy=2026, roles=("prior_year",))], sleep_s=0.3),
        "market": CountingTool([market_ev(1)], sleep_s=0.3),
        "news": CountingTool([news_ev(1)], sleep_s=0.3),
    }
    for name, tool in tools.items():
        monkeypatch.setitem(nodes.TOOL_CALLS, name, tool)
    return tools


def run(question=QUESTION, overrides=None):
    return build_graph(overrides).invoke({"question": question, "repairs": 0})


def nodes_run(state):
    return [t["node"] for t in state["trace"]]


def test_happy_path_runs_tools_once_in_parallel(env):
    t0 = time.perf_counter()
    out = run()
    elapsed = time.perf_counter() - t0
    assert out["status"] == "ok" and out["response"]["disclaimer"]
    assert all(t.calls == 1 for t in env.values())
    assert "retry_prep" not in nodes_run(out)
    # Parallel: four 0.3 s tools finish in well under 4 x 0.3 s, and their intervals overlap.
    assert elapsed < 1.0
    spans = [
        (t["started"], t["started"] + t["ms"] / 1000)
        for t in out["trace"]
        if t["node"] in nodes.TOOL_CALLS
    ]
    assert len(spans) == 4
    assert max(s for s, _ in spans) < min(e for _, e in spans)
    ids = [e.id for e in out["evidence"]]
    assert ids == [f"E{i}" for i in range(1, len(ids) + 1)] and len(ids) == 6
    assert [e.kind for e in out["evidence"]][:2] == ["xbrl_fact", "xbrl_fact"]


def test_period_and_latest_filed_resolved(env):
    out = run()
    assert out["period"]["fiscal_year"] == 2027 and out["period"]["fiscal_period"] == "Q3"
    assert out["latest_filed"] == "2026-12-09"
    assert any("latest filed report" in n for n in out["plan"].notes)
    # every tool saw the resolved period
    assert env["xbrl"].states[0]["period"]["accession_no"] == "Q-FY2027Q3"


def test_failing_tool_yields_partial_and_retries_once(env):
    env["market"].outputs = [ToolError("finnhub and yfinance down")]
    out = run()
    assert out["status"] == "partial"
    assert "market" in out["note"]
    assert env["market"].calls == 2  # first pass + one retry
    assert all(env[t].calls == 1 for t in ("filings_kb", "xbrl", "news"))
    assert nodes_run(out).count("retry_prep") == 1
    assert sum("market" in e for e in out["errors"]) == 2
    assert any(g.startswith("market:") for g in out["gaps"])


def test_unexpected_exception_is_contained(env):
    env["xbrl"].outputs = [RuntimeError("sqlite exploded")]
    out = run()
    assert out["status"] == "partial"
    assert any("RuntimeError" in e for e in out["errors"])


def test_tool_timeout_is_contained(env, monkeypatch):
    monkeypatch.setattr(get_settings(), "TOOL_TIMEOUT_S", 0.5)
    env["news"].sleep_s = 2.0
    t0 = time.perf_counter()
    out = run()
    assert out["status"] == "partial"
    assert any("timed out" in e for e in out["errors"])
    assert time.perf_counter() - t0 < 2.5  # two timeouts (first pass + retry), no 2 s waits


def test_retry_at_most_once_with_broadened_inputs(env):
    env["news"].outputs = [[]]  # always empty
    out = run()
    assert env["news"].calls == 2
    assert nodes_run(out).count("retry_prep") == 1
    assert out["retried_tools"] == ["news"]
    # news window widened by 30 days for the retry only
    assert env["news"].states[0]["news_since"] == "2026-12-09"
    assert env["news"].states[1]["news_since"] == "2026-11-09"
    assert out["status"] == "ok"  # empty is a gap, not a failure
    assert out["gaps"] == ["news: no news since the latest filing"]


def test_retry_filings_kb_drops_sections_and_adds_previous_period(env):
    # The fixture calendar has no FY2027 Q1/Q2: the quarter before FY2027 Q3 is FY2026 Q4,
    # whose chunks carry the 10-K's FY label.
    env["filings_kb"].outputs = [
        [],
        [kb_ev(3), kb_ev(4, fy=2026, fp="FY", role="previous_period"), kb_ev(5, fy=2025)],
    ]
    out = run()
    assert env["filings_kb"].calls == 2
    inputs = env["filings_kb"].states[1]["retry_inputs"]["filings_kb"]
    assert inputs["drop_sections"] is True
    assert inputs["previous_period"]["fiscal_period"] == "Q4"
    assert inputs["previous_period"]["fiscal_year"] == 2026
    chunks = [e for e in out["evidence"] if e.kind == "filing_chunk"]
    assert len(chunks) == 2  # previous-period chunk kept on the retry pass


def test_retry_pass_merges_with_first(env):
    env["news"].outputs = [[], [news_ev(7)]]
    out = run()
    ev = out["evidence"]
    assert len(ev) == 6  # 5 from the first pass + 1 news from the retry
    assert [e.id for e in ev] == [f"E{i}" for i in range(1, 7)]
    assert [e.kind for e in ev[:5]] == ["xbrl_fact"] * 2 + ["market"] + ["filing_chunk"] * 2
    assert ev[-1].kind == "news" and ev[-1].meta["tmp_id"] == "news-7"
    assert out["gaps"] == []


def test_retry_duplicates_are_not_added_twice(env):
    env["filings_kb"].outputs = [[kb_ev(1, fy=2020)], [kb_ev(1), kb_ev(1)]]  # first: wrong period
    out = run()
    assert sum(e.kind == "filing_chunk" for e in out["evidence"]) == 1


def test_repair_at_most_once(env):
    writes = []

    @nodes.traced("verify")
    def failing_verify(state):
        writes.append(state.get("repairs"))
        return {
            "verifier": VerifierReport(
                passed=False, failures=[VerifierFailure(location="bull_case[0]", reason="x")]
            )
        }

    out = run(overrides={"verify": failing_verify})
    names = nodes_run(out)
    assert names.count("write") == 2 and names.count("verify") == 2
    assert out["repairs"] == 1
    assert names[-1] == "finalize"


def test_out_of_universe_ticker_is_refused_without_tools(env, monkeypatch):
    monkeypatch.setattr(
        nodes, "get_llm", fake_get_llm(planner=QueryPlan(ticker="IBM", tools=["xbrl"]))
    )
    out = run("How is IBM doing?")
    assert out["status"] == "refused"
    assert "IBM" in out["note"] and "NVDA" in out["note"]
    assert all(t.calls == 0 for t in env.values())
    assert nodes_run(out) == ["plan", "finalize"]


def test_no_company_is_refused(env, monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", fake_get_llm(planner=QueryPlan(ticker=None)))
    out = run("What is the weather in Paris?")
    assert out["status"] == "refused"


def test_planner_unavailable_is_an_error_not_an_exception(env, monkeypatch):
    monkeypatch.setattr(
        nodes, "get_llm", fake_get_llm(planner=LLMUnavailable("planner", [{"model": "m"}]))
    )
    out = run()
    assert out["status"] == "error" and out["response"]["status"] == "error"
    assert nodes_run(out) == ["plan", "finalize"]


def test_grader_drops_irrelevant_and_survives_outage(env, monkeypatch):
    from app.llm.prompts import GradeResult, GradeVerdict

    # judged items in order: kb-1, kb-2, news-1 -> i1, i2, i3
    monkeypatch.setattr(
        nodes,
        "get_llm",
        fake_get_llm(grader=GradeResult(items=[GradeVerdict(id="i2", relevant=False)])),
    )
    out = run()
    assert [e.meta["tmp_id"] for e in out["evidence"] if e.kind == "filing_chunk"] == ["kb-1"]

    monkeypatch.setattr(
        nodes, "get_llm", fake_get_llm(grader=LLMUnavailable("grader", [{"model": "m"}]))
    )
    out = run()
    assert sum(e.kind == "filing_chunk" for e in out["evidence"]) == 2
    assert any("grader unavailable" in e for e in out["errors"])
    assert out["status"] == "ok"


# --------------------------------------------------------------------------- M4: write/verify
def _memo_saying(text):
    def build(evidence):
        m = simple_memo(evidence)
        return m.model_copy(update={"bull_case": [Claim(text=text, evidence_ids=["E1"])]})

    return build


def test_repair_fixes_a_bad_number(env, monkeypatch):
    fake = FakeWriter(_memo_saying("Revenue was $5.55B."), _memo_saying("Revenue was $1.00B."))
    monkeypatch.setattr(nodes, "write_memo", fake)
    out = run()
    assert nodes_run(out).count("write") == 2 and len(fake.calls) == 2
    assert fake.calls[1]["repair_notes"][0].token == "$5.55B"
    assert out["status"] == "ok" and out["verifier"].passed
    assert out["response"]["memo"].bull_case[0].text == "Revenue was $1.00B."
    assert [c["role"] for c in out["llm_calls"]].count("writer") == 2


def test_unfixable_claim_is_removed_and_status_partial(env, monkeypatch):
    monkeypatch.setattr(nodes, "write_memo", FakeWriter(_memo_saying("Revenue was $5.55B.")))
    out = run()
    assert out["status"] == "partial" and "removed" in out["note"]
    memo = out["response"]["memo"]
    assert memo.bull_case == [] and memo.contradictions_gaps[-1].text.startswith("A statement")
    assert out["verifier"].removed_claims == ["Revenue was $5.55B."]


def test_writer_down_is_error_with_evidence(env, monkeypatch):
    monkeypatch.setattr(nodes, "write_memo", FakeWriter(WriterUnavailable([{"model": "m"}])))
    out = run()
    assert out["status"] == "error" and out["response"]["memo"] is None
    assert out["response"]["evidence"] and nodes_run(out)[-1] == "finalize"


@pytest.mark.parametrize("fy,fp", [(None, None), (2027, "Q3")])
def test_period_in_the_question_beats_the_planner(env, monkeypatch, fy, fp):
    plan = QueryPlan(ticker="NVDA", fiscal_year=fy, fiscal_period=fp, tools=["xbrl"])
    monkeypatch.setattr(nodes, "get_llm", fake_get_llm(planner=plan))
    out = run("What was NVIDIA's gross margin in fiscal Q3 2026?")
    assert out["period"]["fiscal_year"] == 2026 and out["period"]["fiscal_period"] == "Q3"
    assert out["plan"].fiscal_year == 2026
    assert any("taken from the question text" in n for n in out["plan"].notes)


def test_verifier_first_keeps_the_first_report_across_a_repair(env, monkeypatch):
    fake = FakeWriter(_memo_saying("Revenue was $5.55B."), _memo_saying("Revenue was $1.00B."))
    monkeypatch.setattr(nodes, "write_memo", fake)
    out = run()
    assert not out["verifier_first"].passed and out["verifier_first"].failures
    assert out["verifier"].passed


def test_verifier_first_equals_final_when_no_repair(env):
    out = run()
    assert out["verifier_first"].passed and out["verifier_first"] == out["verifier"]


def test_writer_option_selects_the_chain(env, monkeypatch):
    fake = FakeWriter()
    monkeypatch.setattr(nodes, "write_memo", fake)
    build_graph().invoke({"question": QUESTION, "repairs": 0, "writer": "groq"})
    assert [s["provider"] for s in fake.calls[0]["chain"]] == ["groq"]
    run()
    assert fake.calls[1]["chain"][0]["provider"] == "google_genai"


def test_writer_partial_marks_response_partial(env, monkeypatch):
    monkeypatch.setattr(nodes, "write_memo", FakeWriter(partial=True))
    out = run()
    assert out["status"] == "partial" and "reduced evidence" in out["note"]
