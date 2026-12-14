"""Fakes for graph tests: evidence builders, a scripted LLM, counting tools."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime

from app.llm.prompts import GradeResult
from app.memo.schema import Claim, Evidence, Memo, MetricLine, QueryPlan

AS_OF = datetime(2026, 12, 9, tzinfo=UTC)


def xbrl_ev(
    i=1, fy=2027, fp="Q3", roles=("current",), metric="revenue", ticker="NVDA", basis="quarter"
):
    return Evidence(
        id=f"xbrl-{i}",
        kind="xbrl_fact",
        ticker=ticker,
        label=f"Revenue, FY{fy} {fp}",
        value=1e9 * i,
        unit="USD",
        display="$1.00B",
        period=f"FY{fy} {fp}",
        as_of=AS_OF,
        source_name="SEC 10-Q",
        meta={
            "metric": metric,
            "concept": f"us-gaap:Revenues{i}",
            "basis": basis,
            "fiscal_year": fy,
            "fiscal_period": fp,
            "period_start": f"{fy}-0{i % 9 + 1}-01",
            "period_end": f"{fy}-10-25",
            "roles": list(roles),
        },
    )


def kb_ev(
    i=1, fy=2027, fp="Q3", role="period", ticker="NVDA", text="Export controls on data center GPUs."
):
    return Evidence(
        id=f"kb-{i}",
        kind="filing_chunk",
        ticker=ticker,
        label=f"{ticker} 10-Q FY{fy} {fp}, Item 1A",
        period=f"FY{fy} {fp}",
        as_of=AS_OF,
        source_name="SEC 10-Q",
        text=text,
        meta={"fiscal_year": fy, "fiscal_period": fp, "role": role, "point_id": f"p{i}-{fy}{fp}"},
    )


def market_ev(i=1, label="Share price"):
    return Evidence(
        id=f"mkt-{i}",
        kind="market",
        ticker="NVDA",
        label=label,
        value=180.0,
        unit="USD/share",
        display="$180.00",
        as_of=AS_OF,
        source_name="Finnhub quote",
    )


def news_ev(i=1, when=datetime(2026, 12, 10, 15, tzinfo=UTC), ticker="NVDA"):
    return Evidence(
        id=f"news-{i}",
        kind="news",
        ticker=ticker,
        label=f"Headline {i}",
        as_of=when,
        source_name="Reuters via Finnhub",
        citation_url=f"https://news.example/{i}",
        text=f"Nvidia headline {i}",
    )


PLAN = QueryPlan(
    ticker="NVDA",
    intent="valuation_vs_risk",
    tools=["filings_kb", "xbrl", "market", "news"],
    metrics=["revenue"],
    kb_queries=["export restrictions"],
)


class FakeLLM:
    def __init__(self, role, script):
        self.role, self.script = role, script

    def invoke(self, messages):
        out = self.script(messages) if callable(self.script) else self.script
        if isinstance(out, BaseException):
            raise out
        return out, [{"role": self.role, "provider": "fake", "model": "fake", "fallback": False}]


def fake_get_llm(planner=PLAN, grader=None):
    grader = grader if grader is not None else GradeResult()
    calls: dict[str, int] = {"planner": 0, "grader": 0}

    def get_llm(role, _schema):
        calls[role] += 1
        return FakeLLM(role, planner if role == "planner" else grader)

    get_llm.calls = calls  # type: ignore[attr-defined]
    return get_llm


class CountingTool:
    """Returns scripted outputs per call (the last one repeats); sleeps to show parallelism."""

    def __init__(self, *outputs, sleep_s=0.0):
        self.outputs = list(outputs)
        self.calls = 0
        self.states: list[dict] = []
        self.sleep_s = sleep_s
        self.lock = threading.Lock()

    def __call__(self, state):
        with self.lock:
            self.calls += 1
            n = self.calls
            self.states.append(dict(state))
        if self.sleep_s:
            time.sleep(self.sleep_s)
        out = self.outputs[min(n, len(self.outputs)) - 1]
        if isinstance(out, BaseException):
            raise out
        if callable(out):
            return out()
        return [e.model_copy(deep=True) for e in out]


def simple_memo(evidence: list[Evidence], text: str = "Revenue context.") -> Memo:
    """A memo citing the first evidence item, with no figures (passes the verifier)."""
    first = evidence[0] if evidence else None
    ids = [first.id] if first else ["E1"]
    metrics = (
        [MetricLine(name=first.label, display_value=first.display, evidence_id=first.id)]
        if first is not None and first.display
        else []
    )
    return Memo(
        ticker="NVDA",
        question="q",
        key_metrics=metrics,
        bull_case=[Claim(text=text, evidence_ids=ids)],
        bear_case=[],
        recent_catalysts=[],
        contradictions_gaps=[],
    )


class FakeWriter:
    """Stands in for router.write_memo: scripted outcomes per call (the last one repeats);
    a callable outcome gets the evidence; an exception is raised."""

    def __init__(self, *outcomes, model="fake-writer", partial=False):
        self.outcomes = list(outcomes) or [simple_memo]
        self.model, self.partial = model, partial
        self.calls: list[dict] = []

    def __call__(self, question, ticker, period_label, evidence, **kw):
        self.calls.append(
            {"question": question, "period": period_label, "evidence": evidence, **kw}
        )
        out = self.outcomes[min(len(self.calls), len(self.outcomes)) - 1]
        if isinstance(out, BaseException):
            raise out
        memo = out(evidence) if callable(out) else out
        rec = {"role": "writer", "provider": "fake", "model": self.model, "fallback": False}
        meta = {
            "model": self.model,
            "partial": self.partial,
            "skipped": [],
            "calls": [rec],
            "trim": {},
        }
        return memo, meta
