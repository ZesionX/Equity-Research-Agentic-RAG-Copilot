"""M3 + M4 acceptance, live: an NVDA question runs end to end (planner, tools in parallel,
grader, recipes, writer chain, verifier) and every number in the memo passes verification.
Tests that do not need a memo skip the writer (Gemini Flash allows 20 requests a day)."""

from __future__ import annotations

import pytest

from app.graph import nodes
from app.graph.build import build_graph, get_graph
from app.graph.state import TOOL_NODES
from app.memo import verifier

pytestmark = pytest.mark.integration


@nodes.traced("write")
def _no_write(state):
    return {"memo": None, "_note": "skipped in this test"}


def _ask(question: str, write: bool = False) -> dict:
    graph = get_graph() if write else build_graph({"write": _no_write})
    return graph.invoke({"question": question, "repairs": 0})


def test_nvda_question_end_to_end_memo_passes_verification():
    out = _ask(
        "Does NVDA's current valuation look stretched compared to the risks in their latest 10-Q?",
        write=True,
    )
    assert out["status"] in ("ok", "partial"), out.get("errors")
    assert out["plan"].ticker == "NVDA"
    assert out["plan"].fiscal_year is None  # no period named: none invented
    tools = [t for t in out["trace"] if t["node"] in TOOL_NODES]
    assert len(tools) >= 2
    spans = [(t["started"], t["started"] + t["ms"] / 1000) for t in tools]
    assert max(s for s, _ in spans) < min(e for _, e in spans), "tools did not overlap"
    ids = [e.id for e in out["evidence"]]
    assert ids == [f"E{i}" for i in range(1, len(ids) + 1)]
    assert {e.ticker for e in out["evidence"]} == {"NVDA"}
    assert out["response"]["disclaimer"]
    # M4: computed metrics, a memo, and every number traced to cited evidence
    assert any(e.kind == "computed" for e in out["evidence"])
    memo = out["memo"]
    assert memo is not None and memo.ticker == "NVDA", out.get("errors")
    assert memo.key_metrics and (memo.bull_case or memo.bear_case)
    assert out["verifier"].removed_claims == [], out["verifier"].failures
    recheck = verifier.verify(memo, out["evidence"], out["period"])
    assert recheck.passed, recheck.failures


def test_calendar_period_is_matched_by_dates():
    out = _ask("How did Nvidia's gross margin develop in Q3 2025?")
    assert out["period"]["fiscal_year"] == 2026 and out["period"]["fiscal_period"] == "Q3"
    assert any("calendar" in n for n in out["plan"].notes)


def test_out_of_universe_is_refused_before_tools():
    out = _ask("Is IBM's dividend safe?")
    assert out["status"] == "refused"
    assert [t["node"] for t in out["trace"]] == ["plan", "finalize"]
