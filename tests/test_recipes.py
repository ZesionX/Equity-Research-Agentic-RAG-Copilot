from datetime import UTC, datetime

import pytest

from app.analytics import recipes
from app.memo.schema import Evidence, QueryPlan

T0 = datetime(2026, 5, 20, tzinfo=UTC)
T1 = datetime(2026, 12, 9, tzinfo=UTC)
UNITS = {"eps_diluted": "USD/share"}


class Ev:
    """Builds graded evidence with ids E1.. in order."""

    def __init__(self):
        self.items: list[Evidence] = []

    def _id(self):
        return f"E{len(self.items) + 1}"

    def fact(self, metric, fy, fp, basis, value, as_of=T1):
        eid = self._id()
        self.items.append(
            Evidence(
                id=eid,
                kind="xbrl_fact",
                ticker="NVDA",
                label=f"{metric}, FY{fy} {fp}",
                value=value,
                unit=UNITS.get(metric, "USD"),
                display="x",
                period=f"FY{fy} {fp}",
                as_of=as_of,
                source_name="SEC 10-Q",
                meta={"metric": metric, "fiscal_year": fy, "fiscal_period": fp, "basis": basis},
            )
        )
        return eid

    def market(self, label, value, unit):
        eid = self._id()
        self.items.append(
            Evidence(
                id=eid,
                kind="market",
                ticker="NVDA",
                label=label,
                value=value,
                unit=unit,
                display="x",
                as_of=T1,
                source_name="Finnhub quote",
            )
        )
        return eid


def run(ev, metrics, fy=2027, fp="Q3", **kw):
    plan = QueryPlan(ticker="NVDA", metrics=metrics, tools=["xbrl", "market"])
    return recipes.run(plan, {"fiscal_year": fy, "fiscal_period": fp}, ev.items, **kw)


def by_metric(res, metric):
    hits = [e for e in res.computed if e.meta["metric"] == metric]
    assert len(hits) == 1, [e.label for e in res.computed]
    return hits[0]


def test_reported_revenue_needs_no_computed_item_and_margins():
    ev = Ev()
    ev.fact("revenue", 2027, "Q3", "quarter", 200e9)
    ev.fact("gross_profit", 2027, "Q3", "quarter", 150e9)
    ev.fact("net_income", 2027, "Q3", "quarter", 110e9)
    res = run(ev, ["revenue", "gross_margin", "net_margin"])
    assert res.gaps == []
    gm, nm = by_metric(res, "gross_margin"), by_metric(res, "net_margin")
    assert gm.id == "E4" and nm.id == "E5"  # numbering continues after the graded evidence
    assert gm.value == pytest.approx(75.0) and gm.display == "75.0%"
    assert gm.inputs == ["E2", "E1"] and gm.formula == "gross_profit[E2] / revenue[E1]"
    assert gm.period == "FY2027 Q3" and gm.unit == "pct" and gm.kind == "computed"
    assert nm.display == "55.0%"


def test_gross_profit_from_cost_of_revenue():
    ev = Ev()
    ev.fact("revenue", 2027, "Q3", "quarter", 100e9)
    ev.fact("cost_of_revenue", 2027, "Q3", "quarter", 40e9)
    res = run(ev, ["gross_margin"])
    gp = by_metric(res, "gross_profit")
    assert gp.value == pytest.approx(60e9) and gp.display == "$60.00B"
    assert gp.inputs == ["E1", "E2"] and "cost of revenue" in gp.text
    gm = by_metric(res, "gross_margin")
    assert gm.inputs == [gp.id, "E1"] and gm.display == "60.0%"


def test_q4_is_derived_and_growth_uses_both_derived_quarters():
    ev = Ev()
    ev.fact("revenue", 2026, "FY", "fy", 216e9, as_of=T0)
    ev.fact("revenue", 2026, "Q3", "ytd", 148e9)
    ev.fact("revenue", 2025, "FY", "fy", 130e9)
    ev.fact("revenue", 2025, "Q3", "ytd", 91e9)
    res = run(ev, ["revenue", "revenue_growth_yoy"], fy=2026, fp="Q4")
    cur, prior = [e for e in res.computed if e.meta["metric"] == "revenue"]
    assert cur.value == pytest.approx(68e9) and cur.period == "FY2026 Q4 (derived)"
    assert cur.label == "Revenue, FY2026 Q4 (derived)" and cur.inputs == ["E1", "E2"]
    assert cur.formula == "(revenue[E1] - revenue[E2])" and cur.as_of == T1
    assert cur.meta["derived"] and not cur.meta["approximate"]
    assert prior.value == pytest.approx(39e9) and prior.meta["window"] == "prior_year"
    g = by_metric(res, "revenue_growth_yoy")
    assert g.value == pytest.approx((68 - 39) / 39 * 100)
    assert g.inputs == [cur.id, prior.id] and g.label.endswith("FY2026 Q4 vs FY2025 Q4")


def test_derived_q4_eps_is_approximate():
    ev = Ev()
    ev.fact("eps_diluted", 2026, "FY", "fy", 4.90)
    ev.fact("eps_diluted", 2026, "Q3", "ytd", 3.14)
    res = run(ev, ["eps_diluted"], fy=2026, fp="Q4")
    eps = by_metric(res, "eps_diluted")
    assert eps.display == "$1.76" and eps.unit == "USD/share"
    assert eps.meta["approximate"] is True and "Approximate" in eps.text


def test_pe_ttm_sums_four_quarters_with_derived_q4():
    ev = Ev()
    for fp, v in (("Q1", 2.39), ("Q2", 2.46), ("Q3", 2.70)):
        ev.fact("eps_diluted", 2027, fp, "quarter", v)
    ev.fact("eps_diluted", 2026, "FY", "fy", 4.90)
    ev.fact("eps_diluted", 2026, "Q3", "ytd", 3.14)
    price = ev.market("Share price", 180.0, "USD/share")
    res = run(ev, ["pe_ttm"])
    ttm = by_metric(res, "eps_diluted_ttm")
    assert ttm.value == pytest.approx(1.76 + 2.39 + 2.46 + 2.70)
    assert ttm.period == "TTM to FY2027 Q3" and ttm.display == "$9.31"
    assert set(ttm.inputs) == {"E1", "E2", "E3", "E4", "E5"} and ttm.meta["approximate"]
    pe = by_metric(res, "pe_ttm")
    assert pe.value == pytest.approx(180 / 9.31) and pe.display == "19.3x"
    assert pe.inputs == [price, ttm.id] and pe.meta["approximate"] and pe.meta["window"] == "ttm"


def test_pe_ttm_at_fiscal_year_uses_the_fy_fact():
    ev = Ev()
    fy = ev.fact("eps_diluted", 2026, "FY", "fy", 4.90)
    ev.fact("eps_diluted", 2026, "Q3", "ytd", 3.14)
    ev.market("Share price", 180.0, "USD/share")
    res = run(ev, ["pe_ttm"], fy=2026, fp="Q4")
    pe = by_metric(res, "pe_ttm")
    assert pe.inputs == ["E3", fy] and pe.display == "36.7x" and not pe.meta["approximate"]
    assert len(res.computed) == 1


def test_pe_with_negative_ttm_eps_is_nm():
    ev = Ev()
    ev.fact("eps_diluted", 2026, "FY", "fy", -1.0)
    ev.market("Share price", 50.0, "USD/share")
    res = run(ev, ["pe_ttm"], fy=2026, fp="FY")
    pe = by_metric(res, "pe_ttm")
    assert pe.value is None and pe.display == "n/m" and "not positive" in pe.text


def test_missing_price_is_a_gap():
    ev = Ev()
    ev.fact("eps_diluted", 2026, "FY", "fy", 4.9)
    res = run(ev, ["pe_ttm"], fy=2026, fp="FY")
    assert res.computed == []
    assert res.gaps == ["P/E (TTM) not computed: share price unavailable"]


def test_missing_ttm_quarter_names_it():
    ev = Ev()
    for fp, v in (("Q1", 2.39), ("Q2", 2.46), ("Q3", 2.70)):
        ev.fact("eps_diluted", 2027, fp, "quarter", v)
    ev.market("Share price", 180.0, "USD/share")
    res = run(ev, ["pe_ttm"])
    assert res.gaps == ["P/E (TTM) not computed: Diluted EPS for FY2026 Q4 unavailable"]


def test_fcf_ttm_differences_ytd_cash_flows_and_yield():
    ev = Ev()
    # FY2026 Q4 = FY - 9M; FY2027 Q1 quarter; Q2 = 6M - Q1; Q3 = 9M - 6M
    ev.fact("operating_cash_flow", 2026, "FY", "fy", 102.72e9)
    ev.fact("operating_cash_flow", 2026, "Q3", "ytd", 66.53e9)
    ev.fact("operating_cash_flow", 2027, "Q1", "quarter", 50.34e9)
    ev.fact("operating_cash_flow", 2027, "Q2", "ytd", 74.42e9)
    ev.fact("operating_cash_flow", 2027, "Q3", "ytd", 122.67e9)
    ev.fact("capex", 2026, "FY", "fy", 6.04e9)
    ev.fact("capex", 2026, "Q3", "ytd", 4.76e9)
    ev.fact("capex", 2027, "Q1", "quarter", 1.76e9)
    ev.fact("capex", 2027, "Q2", "ytd", 4.43e9)
    ev.fact("capex", 2027, "Q3", "ytd", 8.86e9)
    cap = ev.market("Market cap", 4.4e12, "USD")
    res = run(ev, ["fcf_yield", "fcf_ttm"])
    fcf = by_metric(res, "fcf_ttm")
    ocf = (102.72 - 66.53) + 122.67
    capex = (6.04 - 4.76) + 8.86
    assert fcf.value == pytest.approx((ocf - capex) * 1e9)
    assert fcf.period == "TTM to FY2027 Q3" and len(fcf.inputs) == 10
    assert not fcf.meta["approximate"]
    y = by_metric(res, "fcf_yield")
    assert y.inputs == [fcf.id, cap] and y.value == pytest.approx(fcf.value / 4.4e12 * 100)
    assert res.gaps == []


def test_net_cash_missing_short_term_investments_counts_as_zero():
    ev = Ev()
    ev.fact("cash", 2026, "Q3", "instant", 24e9)
    ev.fact("total_debt", 2026, "Q3", "instant", 59e9)
    res = run(ev, ["net_cash"], fy=2026, fp="Q3")
    nc = by_metric(res, "net_cash")
    assert nc.value == pytest.approx(-35e9) and nc.display == "-$35.00B"
    assert nc.inputs == ["E1", "E2"] and "counted as 0" in nc.text
    assert nc.period == "end of FY2026 Q3"


def test_net_cash_at_q4_uses_fy_balance_sheet():
    ev = Ev()
    ev.fact("cash", 2026, "FY", "instant", 10e9)
    ev.fact("short_term_investments", 2026, "FY", "instant", 39e9)
    ev.fact("total_debt", 2026, "FY", "instant", 8e9)
    res = run(ev, ["net_cash"], fy=2026, fp="Q4")
    assert by_metric(res, "net_cash").value == pytest.approx(41e9)


def test_net_cash_missing_debt_is_a_gap():
    ev = Ev()
    ev.fact("cash", 2026, "Q3", "instant", 24e9)
    res = run(ev, ["net_cash"], fy=2026, fp="Q3")
    assert res.gaps == ["Net cash not computed: total debt at end of FY2026 Q3 unavailable"]


def test_not_meaningful_metric_is_a_gap_line():
    ev = Ev()
    res = run(ev, ["gross_margin", "net_cash"], skip={"gross_margin", "net_cash"}, profile="bank")
    assert res.gaps == [
        "Gross margin is not meaningful for banks.",
        "Net cash is not meaningful for banks.",
    ]


def test_zero_prior_is_a_gap_not_an_exception():
    ev = Ev()
    ev.fact("eps_diluted", 2027, "Q3", "quarter", 1.0)
    ev.fact("eps_diluted", 2026, "Q3", "quarter", 0.0)
    res = run(ev, ["eps_growth_yoy"])
    assert res.gaps == ["Diluted EPS growth (YoY) not computed: prior is zero"]


def test_default_metrics_when_plan_names_none():
    ev = Ev()
    ev.fact("revenue", 2027, "Q3", "quarter", 100e9)
    ev.fact("net_income", 2027, "Q3", "quarter", 50e9)
    ev.fact("eps_diluted", 2027, "Q3", "quarter", 2.0)
    res = run(ev, [])
    assert [e.meta["metric"] for e in res.computed] == ["net_margin"]


def test_gap_evidence():
    items = recipes.gap_evidence(["a", "b"], "NVDA", 7)
    assert [(e.id, e.kind, e.text) for e in items] == [("E7", "gap", "a"), ("E8", "gap", "b")]
