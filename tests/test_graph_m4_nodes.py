"""compute / write / verify nodes (M4), called directly with crafted state."""

from __future__ import annotations

from datetime import UTC, datetime

from app.graph import nodes
from app.llm.router import WriterUnavailable
from app.memo import verifier
from app.memo.schema import Claim, QueryPlan, VerifierFailure, VerifierReport
from tests.graph_fakes import FakeWriter, simple_memo
from tests.test_recipes import Ev

PERIOD = {
    "fiscal_year": 2027,
    "fiscal_period": "Q3",
    "period_end": "2026-10-25",
    "accession_no": "x",
}
PLAN = QueryPlan(
    ticker="NVDA", tools=["xbrl", "market"], metrics=["revenue", "revenue_growth_yoy", "pe_ttm"]
)


def graded():
    ev = Ev()
    ev.fact("revenue", 2027, "Q3", "quarter", 115.84e9)
    ev.fact("revenue", 2026, "Q3", "quarter", 57.01e9)
    for it in ev.items:
        it.display = "$115.84B" if it.id == "E1" else "$57.01B"
    ev.market("Share price", 180.0, "USD/share")
    return ev.items


def state(**kw):
    return {
        "question": "Is NVDA expensive?",
        "plan": PLAN,
        "period": PERIOD,
        "repairs": 0,
        "evidence": graded(),
        "gaps": ["news: no news since the latest filing"],
        **kw,
    }


# --------------------------------------------------------------------------- compute
def test_compute_appends_computed_and_gap_items():
    out = nodes.compute_node(state())
    ev = out["evidence"]
    assert [e.id for e in ev] == [f"E{i}" for i in range(1, len(ev) + 1)]
    growth = next(e for e in ev if e.meta.get("metric") == "revenue_growth_yoy")
    assert growth.display == "103.2%" and growth.inputs == ["E1", "E2"]
    gaps = [e for e in ev if e.kind == "gap"]
    assert [g.text for g in gaps] == [
        "news: no news since the latest filing",
        "P/E (TTM) not computed: Diluted EPS for FY2026 Q4 unavailable",
    ]
    assert out["gaps"] == [g.text for g in gaps]
    # idempotent: computed and gap items are rebuilt, not duplicated
    again = nodes.compute_node(state(evidence=ev, gaps=out["gaps"]))
    assert [e.id for e in again["evidence"]] == [e.id for e in ev]


def test_compute_bank_not_meaningful(monkeypatch):
    plan = QueryPlan(ticker="JPM", tools=["xbrl"], metrics=["gross_margin"])
    out = nodes.compute_node(state(plan=plan, evidence=[], gaps=[]))
    assert [e.text for e in out["evidence"]] == ["Gross margin is not meaningful for banks."]


# --------------------------------------------------------------------------- write
def test_write_first_pass(monkeypatch):
    fake = FakeWriter()
    monkeypatch.setattr(nodes, "write_memo", fake)
    out = nodes.write_node(state())
    assert out["memo"].ticker == "NVDA" and out["memo"].question == "Is NVDA expensive?"
    assert out["repairs"] == 0 and out["memo_meta"]["model"] == "fake-writer"
    assert out["llm_calls"][0]["role"] == "writer"
    assert fake.calls[0]["period"] == "FY2027 Q3" and fake.calls[0]["repair_notes"] is None


def test_write_repair_pass_sends_previous_memo_and_failures(monkeypatch):
    fake = FakeWriter()
    monkeypatch.setattr(nodes, "write_memo", fake)
    prev = simple_memo(graded())
    fails = [VerifierFailure(location="bull_case[0]", token="$1", reason="x")]
    out = nodes.write_node(state(memo=prev, verifier=VerifierReport(passed=False, failures=fails)))
    assert out["repairs"] == 1
    assert fake.calls[0]["previous"] is prev and fake.calls[0]["repair_notes"] == fails


def test_writer_unavailable_is_fatal_on_first_pass(monkeypatch):
    monkeypatch.setattr(nodes, "write_memo", FakeWriter(WriterUnavailable([{"model": "m"}])))
    out = nodes.write_node(state())
    assert out["memo"] is None and out["fatal"] and out["llm_calls"] == [{"model": "m"}]


def test_writer_unavailable_on_repair_keeps_first_memo(monkeypatch):
    monkeypatch.setattr(nodes, "write_memo", FakeWriter(WriterUnavailable([])))
    prev = simple_memo(graded())
    rep = VerifierReport(passed=False, failures=[VerifierFailure(location="x", reason="y")])
    out = nodes.write_node(state(memo=prev, verifier=rep))
    assert "memo" not in out and "fatal" not in out and out["repairs"] == 1


# --------------------------------------------------------------------------- verify
def memo_with(*claims):
    m = simple_memo(graded())
    return m.model_copy(update={"bull_case": list(claims)})


def test_verify_pass():
    m = memo_with(Claim(text="Revenue was $115.84B in FY2027 Q3.", evidence_ids=["E1"]))
    out = nodes.verify_node(state(memo=m))
    assert out["verifier"].passed and out["memo"].bull_case == m.bull_case


def test_verify_fail_with_repair_left_routes_back_unchanged():
    m = memo_with(Claim(text="Revenue was $99.00B.", evidence_ids=["E1"]))
    out = nodes.verify_node(state(memo=m))
    assert not out["verifier"].passed and "memo" not in out


def test_verify_fail_after_last_repair_removes_claim():
    m = memo_with(
        Claim(text="Revenue was $99.00B.", evidence_ids=["E1"]),
        Claim(text="Revenue was $115.84B.", evidence_ids=["E1"]),
    )
    out = nodes.verify_node(state(memo=m, repairs=1))
    assert out["verifier"].removed_claims == ["Revenue was $99.00B."]
    assert [c.text for c in out["memo"].bull_case] == ["Revenue was $115.84B."]
    gap = out["evidence"][-1]
    assert gap.kind == "gap" and gap.text == verifier.REMOVED_LINE
    assert out["memo"].contradictions_gaps[-1].evidence_ids == [gap.id]


def test_verify_flags_stale_market_data(monkeypatch):
    m = memo_with(Claim(text="The shares last traded at $180.00.", evidence_ids=["E3"]))
    items = graded()
    items[2].as_of = datetime(2026, 11, 2, 21, tzinfo=UTC)
    out = nodes.verify_node(state(memo=m, evidence=items))
    assert out["verifier"].passed
    stale = out["memo"].contradictions_gaps[-1]
    assert stale.evidence_ids == ["E3"] and "2026-11-02" in stale.text


def test_verify_without_memo():
    assert nodes.verify_node(state(memo=None))["verifier"] is None
