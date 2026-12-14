"""xbrl tool on a fixture facts.db shaped like the real store (see DECISIONS.md M1/M2).

NVDA calendar (FY ends late January), 10-Q quarters plus 6/9-month YTD duplicates, cash flows
reported YTD only, an AMZN-style trailing-twelve-month row (basis 'fy' under a Q label), a
company without gross profit, and JPM under the bank profile.
"""

from datetime import date, timedelta

import pytest

from app.core.db import UPSERT_FACT, init_facts_db
from app.memo.schema import QueryPlan
from app.tools.common import FiscalPeriod, ToolError
from app.tools.xbrl import get_facts, ttm_quarters

REV = "us-gaap:Revenues"
REV2 = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
COR = "us-gaap:CostOfRevenue"
GP = "us-gaap:GrossProfit"
NI = "us-gaap:NetIncomeLoss"
EPS = "us-gaap:EarningsPerShareDiluted"
OCF = "us-gaap:NetCashProvidedByUsedInOperatingActivities"
CAPEX = "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment"
CASH = "us-gaap:CashAndCashEquivalentsAtCarryingValue"
DEBT = "us-gaap:LongTermDebt"

# FY start dates and quarter ends (NVDA-like). FY2026 = 2025-01-27 .. 2026-01-25.
FY = {
    2025: (date(2024, 1, 29), [date(2024, 4, 28), date(2024, 7, 28), date(2024, 10, 27)],
           date(2025, 1, 26)),
    2026: (date(2025, 1, 27), [date(2025, 4, 27), date(2025, 7, 27), date(2025, 10, 26)],
           date(2026, 1, 25)),
    2027: (date(2026, 1, 26), [date(2026, 4, 26), date(2026, 7, 26), date(2026, 10, 25)], None),
}  # fmt: skip


def _acc(ticker, y, fp):
    return f"{ticker}-{y}-{fp}"


def _filed(end):
    return (end + timedelta(days=30)).isoformat()


@pytest.fixture
def conn():
    c = init_facts_db(":memory:")
    for ticker, cik in (("NVDA", "0001045810"), ("GOOGL", "0001652044"), ("JPM", "0000019617")):
        for y, (_start, qends, fy_end) in FY.items():
            for i, end in enumerate(qends, 1):
                c.execute(
                    "INSERT INTO periods VALUES (?,?,?,?,?,?,?,?,?)",
                    (_acc(ticker, y, f"Q{i}"), ticker, cik, "10-Q", y, f"Q{i}",
                     end.isoformat(), _filed(end), f"https://sec/{ticker}/{y}Q{i}"),
                )  # fmt: skip
            if fy_end:
                c.execute(
                    "INSERT INTO periods VALUES (?,?,?,?,?,?,?,?,?)",
                    (_acc(ticker, y, "FY"), ticker, cik, "10-K", y, "FY", fy_end.isoformat(),
                     _filed(fy_end), f"https://sec/{ticker}/{y}FY"),
                )  # fmt: skip
    c.commit()
    return c


def _put(c, ticker, concept, y, fp, basis, value, unit="USD", start=None, end=None, form=None):
    fy_start, qends, fy_end = FY[y]
    if end is None:
        end = fy_end if fp == "FY" else qends[int(fp[1]) - 1]
    if basis == "instant":
        start_s, days = "", None
    else:
        start = start or (
            fy_start if basis in ("ytd", "fy") or fp == "Q1" else qends[int(fp[1]) - 2]
        )
        if fp != "Q1" and basis == "quarter":
            start = qends[int(fp[1]) - 2] + timedelta(days=1)
        start_s, days = start.isoformat(), (end - start).days
    form = form or ("10-K" if fp == "FY" else "10-Q")
    c.execute(
        UPSERT_FACT,
        (ticker, concept, unit, start_s, end.isoformat(), days, basis, value, y, fp, form,
         _acc(ticker, y, fp), _filed(end)),
    )  # fmt: skip


def _flows(c, ticker, concept, quarters: dict, unit="USD", ytd_only=False):
    """quarters: {(y, 'Q1'): v, ...} single-quarter values; writes quarter, YTD and FY rows."""
    for y in FY:
        qs = [quarters.get((y, f"Q{i}")) for i in range(1, 5)]
        cum = 0.0
        for i, v in enumerate(qs[:3], 1):
            if v is None:
                break
            cum += v
            if i == 1 or not ytd_only:
                _put(c, ticker, concept, y, f"Q{i}", "quarter", v, unit)
            if i > 1:
                _put(c, ticker, concept, y, f"Q{i}", "ytd", cum, unit)
        if FY[y][2] and qs[3] is not None:
            _put(c, ticker, concept, y, "FY", "fy", cum + qs[3], unit)


def _series(base):
    return {(y, f"Q{i}"): base * (y - 2024) + i for y in FY for i in range(1, 5)}


@pytest.fixture
def nvda(conn):
    _flows(conn, "NVDA", REV, _series(100.0))
    _flows(conn, "NVDA", COR, _series(30.0))
    _flows(conn, "NVDA", GP, _series(70.0))
    _flows(conn, "NVDA", NI, _series(50.0))
    _flows(conn, "NVDA", EPS, _series(1.0), unit="USD/shares")
    _flows(conn, "NVDA", OCF, _series(40.0), ytd_only=True)
    _flows(conn, "NVDA", CAPEX, _series(5.0), ytd_only=True)
    for y in FY:
        for i in (1, 2, 3):
            _put(conn, "NVDA", CASH, y, f"Q{i}", "instant", 1000.0 * y + i)
            _put(conn, "NVDA", DEBT, y, f"Q{i}", "instant", 10.0 * y + i)
        if FY[y][2]:
            _put(conn, "NVDA", CASH, y, "FY", "instant", 1000.0 * y + 4)
    conn.commit()
    return conn


def _by(evs):
    return {(e.meta["metric"], e.meta["fiscal_year"], e.meta["fiscal_period"], e.meta["basis"]): e
            for e in evs}  # fmt: skip


def _plan(metrics, ticker="NVDA"):
    return QueryPlan(ticker=ticker, metrics=metrics, tools=["xbrl"])


# --------------------------------------------------------------------------- tests
def test_ttm_quarters_wrap_fiscal_years():
    got = [q.label for q in ttm_quarters(FiscalPeriod(2027, "Q1"))]
    assert got == ["FY2026 Q2", "FY2026 Q3", "FY2026 Q4", "FY2027 Q1"]
    assert [q.label for q in ttm_quarters(FiscalPeriod(2026, "FY"))][-1] == "FY2026 Q4"


def test_quarter_request_returns_period_and_prior_year_quarters_only(nvda):
    evs = get_facts(_plan(["revenue"]), {"fiscal_year": 2026, "fiscal_period": "Q3"}, conn=nvda)
    keys = set(_by(evs))
    assert keys == {("revenue", 2026, "Q3", "quarter"), ("revenue", 2025, "Q3", "quarter")}
    cur = _by(evs)[("revenue", 2026, "Q3", "quarter")]
    assert cur.value == 203.0  # the 3-month value, not the 9-month YTD (201+202+203 = 606)
    assert cur.meta["roles"] == ["current"]
    assert cur.label == "Revenue, FY2026 Q3" and cur.period == "FY2026 Q3"
    assert cur.unit == "USD" and cur.display == "$203"
    assert cur.source_name == "SEC 10-Q"
    assert cur.citation_url == "https://sec/NVDA/2026Q3"
    assert cur.as_of.isoformat() == "2025-11-25T00:00:00+00:00"
    assert cur.meta["concept"] == REV
    assert [e.id for e in evs] == ["xbrl-1", "xbrl-2"]


def test_ytd_is_never_returned_as_a_quarter(nvda):
    evs = get_facts(_plan(["revenue", "eps_diluted"]), {"fiscal_year": 2026,
                    "fiscal_period": "Q2"}, conn=nvda)  # fmt: skip
    assert all(e.meta["basis"] == "quarter" for e in evs)
    assert all(e.meta["duration_days"] < 100 for e in evs)


def test_concept_fallback_uses_first_concept_with_a_value(conn):
    _flows(conn, "NVDA", REV2, _series(100.0))  # only the second revenue concept is reported
    evs = get_facts(_plan(["revenue"]), FiscalPeriod(2026, "Q1"), conn=conn)
    assert {e.meta["concept"] for e in evs} == {REV2}
    assert len(evs) == 2


def test_one_concept_per_metric_anchored_on_the_requested_period(conn):
    # COST-like tag switch: older periods under Revenues, everything under RevenueFromContract
    _flows(conn, "NVDA", REV, {k: v for k, v in _series(100.0).items() if k[0] == 2025})
    _flows(conn, "NVDA", REV2, _series(100.0))
    evs = get_facts(_plan(["revenue", "ps_ttm"]), FiscalPeriod(2026, "Q2"), conn=conn)
    # REV covers FY2025 too, but the requested period only has REV2: the series stays on REV2
    assert {e.meta["concept"] for e in evs} == {REV2}


def test_slot_missing_in_primary_concept_falls_back(conn):
    _flows(conn, "NVDA", REV, {k: v for k, v in _series(100.0).items() if k[0] == 2025})
    _flows(conn, "NVDA", REV2, {k: v for k, v in _series(100.0).items() if k[0] >= 2026})
    evs = get_facts(_plan(["revenue"]), FiscalPeriod(2026, "Q2"), conn=conn)
    assert {(e.meta["fiscal_year"], e.meta["concept"]) for e in evs} == {(2026, REV2), (2025, REV)}


def test_q4_request_returns_fy_and_nine_month_ytd(nvda):
    evs = get_facts(_plan(["net_margin"]), FiscalPeriod(2026, "Q4"), conn=nvda)
    keys = set(_by(evs))
    for base in ("net_income", "revenue"):
        for y in (2026, 2025):
            assert (base, y, "FY", "fy") in keys
            assert (base, y, "Q3", "ytd") in keys
    assert not any(k[2] == "Q4" for k in keys)


def test_ttm_eps_wraps_year_with_q4_inputs(nvda):
    evs = get_facts(_plan(["pe_ttm"]), FiscalPeriod(2027, "Q1"), conn=nvda)
    assert set(_by(evs)) == {
        ("eps_diluted", 2026, "Q2", "quarter"),
        ("eps_diluted", 2026, "Q3", "quarter"),
        ("eps_diluted", 2026, "FY", "fy"),  # Q4 = FY - 9M YTD (math node)
        ("eps_diluted", 2026, "Q3", "ytd"),
        ("eps_diluted", 2027, "Q1", "quarter"),
    }
    eps = _by(evs)[("eps_diluted", 2026, "Q2", "quarter")]
    assert eps.unit == "USD/share" and eps.display == "$4.00"
    assert all(e.meta["roles"] == ["ttm"] for e in evs)


def test_ttm_cash_flow_returns_ytd_inputs_for_differencing(nvda):
    evs = get_facts(_plan(["fcf_ttm"]), FiscalPeriod(2027, "Q3"), conn=nvda)
    keys = set(_by(evs))
    for base in ("operating_cash_flow", "capex"):
        assert keys >= {
            (base, 2026, "FY", "fy"),
            (base, 2026, "Q3", "ytd"),  # Q4 FY2026 = FY - 9M
            (base, 2027, "Q1", "quarter"),  # Q1 is a 3-month fact
            (base, 2027, "Q2", "ytd"),  # Q2 = 6M - Q1
            (base, 2027, "Q3", "ytd"),  # Q3 = 9M - 6M
        }
        assert (base, 2027, "Q2", "quarter") not in keys


def test_trailing_twelve_month_row_under_q_label_is_not_an_fy(nvda):
    # AMZN-style: a 12-month OCF ending at Q1, labelled Q1 with basis 'fy'
    _put(nvda, "NVDA", OCF, 2027, "Q1", "fy", 999.0, start=date(2025, 4, 28))
    evs = get_facts(_plan(["fcf_ttm"]), FiscalPeriod(2027, "Q1"), conn=nvda)
    q1 = _by(evs)[("operating_cash_flow", 2027, "Q1", "quarter")]
    assert q1.value != 999.0
    assert all(e.value != 999.0 for e in evs)


def test_missing_gross_profit_returns_cost_of_revenue(conn):
    _flows(conn, "GOOGL", REV, _series(100.0))
    _flows(conn, "GOOGL", COR, _series(40.0))
    evs = get_facts(_plan(["gross_margin"], "GOOGL"), FiscalPeriod(2026, "Q3"), conn=conn)
    keys = set(_by(evs))
    assert ("cost_of_revenue", 2026, "Q3", "quarter") in keys
    assert ("revenue", 2026, "Q3", "quarter") in keys
    assert not any(k[0] == "gross_profit" for k in keys)


def test_reported_gross_profit_skips_cost_of_revenue(nvda):
    evs = get_facts(_plan(["gross_margin"]), FiscalPeriod(2026, "Q3"), conn=nvda)
    assert {k[0] for k in _by(evs)} == {"gross_profit", "revenue"}


def test_balance_sheet_instants_for_net_cash(nvda):
    evs = get_facts(_plan(["net_cash"]), FiscalPeriod(2026, "Q4"), conn=nvda)
    by = _by(evs)
    assert by[("cash", 2026, "FY", "instant")].value == 1000.0 * 2026 + 4  # Q4 -> FY year end
    assert by[("cash", 2026, "FY", "instant")].label == "Cash and cash equivalents, end of FY2026"
    assert ("cash", 2025, "FY", "instant") in by
    assert not any(k[0] == "short_term_investments" for k in by)  # none reported: no evidence


def test_bank_profile_skips_not_meaningful_and_adds_extra_facts(conn):
    _flows(conn, "JPM", "us-gaap:RevenuesNetOfInterestExpense", _series(100.0))
    _flows(conn, "JPM", REV, _series(999.0))  # must lose to the bank override
    _flows(conn, "JPM", "us-gaap:InterestIncomeExpenseNet", _series(60.0))
    _flows(conn, "JPM", "us-gaap:NoninterestIncome", _series(40.0))
    _flows(conn, "JPM", GP, _series(1.0))
    plan = _plan(["revenue", "gross_margin", "net_cash", "fcf_ttm"], "JPM")
    evs = get_facts(plan, FiscalPeriod(2026, "Q3"), conn=conn)
    bases = {k[0] for k in _by(evs)}
    assert bases == {"revenue", "net_interest_income", "noninterest_income"}
    rev = _by(evs)[("revenue", 2026, "Q3", "quarter")]
    assert rev.meta["concept"] == "us-gaap:RevenuesNetOfInterestExpense"
    assert rev.value == 203.0


def test_no_period_means_latest_report(nvda):
    evs = get_facts(_plan(["revenue"]), None, conn=nvda)
    assert {(e.meta["fiscal_year"], e.meta["fiscal_period"]) for e in evs} == {
        (2027, "Q3"),
        (2026, "Q3"),
    }


def test_default_metrics_and_market_only_metrics(nvda):
    assert {e.meta["metric"] for e in get_facts(_plan([]), FiscalPeriod(2026, "Q3"),
            conn=nvda)} == {"revenue", "net_income", "eps_diluted"}  # fmt: skip
    assert get_facts(_plan(["price", "market_cap"]), FiscalPeriod(2026, "Q3"), conn=nvda) == []


def test_shared_inputs_are_returned_once(nvda):
    evs = get_facts(_plan(["revenue", "revenue_growth_yoy", "net_margin", "ps_ttm"]),
                    FiscalPeriod(2026, "Q3"), conn=nvda)  # fmt: skip
    keys = [(e.meta["metric"], e.meta["fiscal_year"], e.meta["fiscal_period"], e.meta["basis"])
            for e in evs]  # fmt: skip
    assert len(keys) == len(set(keys))
    cur = _by(evs)[("revenue", 2026, "Q3", "quarter")]
    assert cur.meta["roles"] == ["current", "ttm"]


def test_no_ticker_is_a_tool_error(nvda):
    with pytest.raises(ToolError):
        get_facts(QueryPlan(metrics=["revenue"]), None, conn=nvda)
