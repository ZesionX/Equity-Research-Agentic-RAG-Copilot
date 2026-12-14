from datetime import UTC, datetime

import pytest

from app.memo import verifier as v
from app.memo.guardrails import advice_violation
from app.memo.schema import Claim, Evidence, Memo, MetricLine
from app.tools.common import FiscalPeriod

T = datetime(2026, 12, 9, 21, tzinfo=UTC)
PERIOD = {"fiscal_year": 2027, "fiscal_period": "Q3"}


def ev(
    i,
    kind="xbrl_fact",
    value=None,
    unit=None,
    display=None,
    fy=2027,
    fp="Q3",
    text=None,
    as_of=T,
    label=None,
    **meta,
):
    m = {"fiscal_year": fy, "fiscal_period": fp, **meta} if kind == "xbrl_fact" else meta
    return Evidence(
        id=f"E{i}",
        kind=kind,
        ticker="NVDA",
        label=label or f"item {i}",
        value=value,
        unit=unit,
        display=display,
        period=f"FY{fy} {fp}",
        as_of=as_of,
        source_name="test",
        text=text,
        meta=m,
    )


EVIDENCE = [
    ev(1, value=57_006_000_000, unit="USD", display="$57.01B"),  # revenue FY2027 Q3
    ev(2, value=1.30, unit="USD/share", display="$1.30"),
    ev(3, kind="computed", value=73.56, unit="pct", display="73.6%", anchor="FY2027 Q3"),
    ev(4, kind="computed", value=45.21, unit="x", display="45.2x", anchor="FY2027 Q3"),
    ev(5, kind="market", value=4.52e12, unit="USD", display="$4.52T"),
    ev(
        6,
        kind="news",
        text="Analysts raised their price target to $250 after sales of "
        "$57.0 billion; Mizuho reiterates outperform.",
    ),
    ev(
        7,
        kind="filing_chunk",
        text="Data center revenue was $51.2 billion, up 66% from a year ago.",
    ),
    ev(8, value=35_082_000_000, unit="USD", display="$35.08B", fy=2025, fp="Q3"),  # out of window
    ev(9, kind="computed", value=-35e9, unit="USD", display="-$35.00B", anchor="FY2027 Q3"),
    ev(10, kind="gap", text="P/E (TTM) not computed: Diluted EPS for FY2026 Q4 unavailable"),
    ev(11, kind="computed", value=12.0, unit="pct", display="12.0%", anchor="FY2026 Q3"),
]


def memo(**sections):
    base = {
        "ticker": "NVDA",
        "question": "q",
        "key_metrics": [],
        "bull_case": [],
        "bear_case": [],
        "recent_catalysts": [],
        "contradictions_gaps": [],
    }
    return Memo(**{**base, **sections})


def claim(text, *ids):
    return Claim(text=text, evidence_ids=list(ids))


def run(m):
    return v.verify(m, EVIDENCE, PERIOD)


# --------------------------------------------------------------------------- tokens
@pytest.mark.parametrize(
    "text,expected",
    [
        ("Revenue was $57.01B in FY2027 Q3 (10-Q, Item 1A).", [("$57.01B", 57.01e9)]),
        ("Gross margin 73.6% and P/E 45.2x", [("73.6%", 73.6), ("45.2x", 45.2)]),
        ("Net cash was -$35.00B", [("-$35.00B", 35e9)]),
        ("EPS of $1.30 over 4 quarters in 2026", [("$1.30", 1.30)]),
        ("a 9-month figure, the 3rd quarter, 12/09/2026 at 4:00 pm, Dec 9, 2026", []),
        ("quoted 2026-12-09T21:00 after a 10:1 split", []),
        ("revenue of $57.0 billion and 150 bps", [("$57.0 billion", 57e9), ("150 bps", 1.5)]),
        ("2,500 employees and 36,000.5 units", [("2,500", 2500), ("36,000.5", 36000.5)]),
        ("cites [E12] and E3", []),
        ("shares 24.30B shares", [("24.30B", 24.3e9)]),
        ("margin rose in March 2026 and on 5 June", []),
        ("Margins may 12x", [("12x", 12)]),
    ],
)
def test_tokens(text, expected):
    got = [(t.text, t.value) for t in v.tokens(text)]
    assert [g[0] for g in got] == [e[0] for e in expected]
    for (_, gv), (_, evv) in zip(got, expected, strict=True):
        assert gv == pytest.approx(evv)


def test_tolerance_half_last_digit_or_half_percent():
    (t,) = v.tokens("$57.01B")
    assert t.tol == pytest.approx(max(0.005e9, 0.005 * 57.01e9))
    (t,) = v.tokens("$1.30")
    assert t.tol == pytest.approx(0.0065)  # 0.5% relative beats half a cent
    (t,) = v.tokens("$57B")
    assert t.tol == pytest.approx(0.5e9)  # "$57B" allows 56.5-57.5B


# --------------------------------------------------------------------------- claims
def test_good_memo_passes():
    m = memo(
        key_metrics=[MetricLine(name="Revenue", display_value="$57.01B", evidence_id="E1")],
        bull_case=[
            claim("Revenue reached $57.01B in FY2027 Q3 with a 73.6% gross margin.", "E1", "E3"),
            claim("Data center revenue was $51.2 billion, up 66%.", "E7"),
        ],
        bear_case=[claim("The stock trades at 45.2x TTM earnings, market cap $4.52T.", "E4", "E5")],
        recent_catalysts=[claim("Analysts raised their price target to $250.", "E6")],
        contradictions_gaps=[
            claim("P/E (TTM) not computed: Diluted EPS for FY2026 Q4 unavailable.", "E10"),
            claim("Net cash was -$35.00B at quarter end.", "E9"),
        ],
    )
    rep = run(m)
    assert rep.passed, rep.failures


def test_rounded_number_within_tolerance_passes_and_sign_is_ignored():
    rep = run(memo(bull_case=[claim("Revenue of about $57.0B; net debt of $35.00B.", "E1", "E9")]))
    assert rep.passed, rep.failures


def test_number_not_in_cited_evidence_fails():
    rep = run(memo(bull_case=[claim("Revenue was $58.20B.", "E1")]))
    assert not rep.passed
    (f,) = rep.failures
    assert (f.location, f.token) == ("bull_case[0]", "$58.20B")


def test_number_from_uncited_item_fails():
    rep = run(memo(bear_case=[claim("Gross margin was 73.6%.", "E1")]))
    assert [f.token for f in rep.failures] == ["73.6%"]


def test_unit_family_must_match():
    rep = run(memo(bull_case=[claim("Margin was 1.30%.", "E2")]))  # E2 is USD/share
    assert not rep.passed


def test_text_items_need_the_exact_token():
    ok = run(memo(bull_case=[claim("Sales were $57.0 billion.", "E6")]))
    bad = run(memo(bull_case=[claim("Sales were $57.01B.", "E6")]))
    assert ok.passed and not bad.passed


def test_structure_checks():
    rep = run(memo(bull_case=[claim("Revenue grew.", "E99")]))
    assert "unknown evidence" in rep.failures[0].reason
    rep = run(
        memo(key_metrics=[MetricLine(name="Revenue", display_value="$57.0B", evidence_id="E1")])
    )
    assert rep.failures[0].location == "key_metrics[0]" and "exactly" in rep.failures[0].reason
    rep = run(memo(key_metrics=[MetricLine(name="x", display_value="$1", evidence_id="E42")]))
    assert not rep.passed
    rep = run(memo(key_metrics=[MetricLine(name="DC", display_value="$51.2B", evidence_id="E7")]))
    assert "no display figure" in rep.failures[0].reason  # a filing chunk has no display


def test_period_check():
    rep = run(memo(bear_case=[claim("Revenue was $35.08B.", "E8")]))
    assert "outside FY2027 Q3" in rep.failures[0].reason
    rep = run(memo(bear_case=[claim("Growth was 12.0%.", "E11")]))
    assert "computed for FY2026 Q3" in rep.failures[0].reason


def test_allowed_labels_cover_prior_year_and_ttm():
    got = v.allowed_labels(FiscalPeriod(2027, "Q3"))
    assert {(2027, "Q3"), (2026, "Q3"), (2027, "Q1"), (2027, "Q2"), (2026, "FY")} <= got
    assert (2025, "Q3") not in got and (2026, "Q2") not in got
    q4 = v.allowed_labels(FiscalPeriod(2026, "Q4"))
    assert {(2026, "FY"), (2026, "Q3"), (2025, "FY"), (2025, "Q3"), (2026, "Q1")} <= q4


def test_advice_language():
    rep = run(memo(bull_case=[claim("Investors should buy ahead of earnings.", "E1")]))
    assert rep.failures[0].reason == "advice language"
    rep = run(memo(bull_case=[claim("We see a price target of $250.", "E1")]))
    assert {f.reason for f in rep.failures} >= {"advice language"}
    # reported by a cited news item: allowed
    assert run(memo(recent_catalysts=[claim("Mizuho reiterates outperform.", "E6")])).passed
    assert advice_violation("This is an Overweight call", []) == "Overweight"
    assert advice_violation("Margins could hold up", []) is None


def test_remove_failing_adds_one_gap_line():
    m = memo(
        key_metrics=[MetricLine(name="Revenue", display_value="$57.0B", evidence_id="E1")],
        bull_case=[claim("Revenue was $58.20B.", "E1"), claim("Margin 73.6%.", "E3")],
        bear_case=[claim("Revenue was $99.00B.", "E1")],
    )
    rep = run(m)
    new, removed = v.remove_failing(m, rep, "E12")
    assert [c.text for c in new.bull_case] == ["Margin 73.6%."]
    assert new.bear_case == [] and new.key_metrics == []
    assert len(removed) == 3
    assert new.contradictions_gaps == [Claim(text=v.REMOVED_LINE, evidence_ids=["E12"])]


def test_stale_market():
    old = ev(
        20,
        kind="market",
        value=180.0,
        unit="USD/share",
        display="$180.00",
        as_of=datetime(2026, 12, 3, 21, tzinfo=UTC),
    )
    fresh = ev(
        21,
        kind="market",
        value=181.0,
        unit="USD/share",
        display="$181.00",
        as_of=datetime(2026, 12, 4, 21, tzinfo=UTC),
    )  # Friday close
    items = [*EVIDENCE, old, fresh]
    m = memo(bull_case=[claim("Price $180.00 / $181.00.", "E20", "E21")])
    monday = datetime(2026, 12, 7, 15, tzinfo=UTC)
    assert [e.id for e in v.stale_market(m, items, monday)] == ["E20"]
    assert v.previous_trading_day(monday.date()).isoformat() == "2026-12-04"
