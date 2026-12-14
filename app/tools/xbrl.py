"""xbrl tool (SPEC.md, "Tool contracts" / `xbrl`): reported facts from SQLite as evidence.

`get_facts(plan, period)` turns each requested metric into the reported facts its recipe needs
and returns them as `xbrl_fact` evidence. It does no arithmetic: Q4 values, single quarters
from year-to-date cash flows, gross profit and every ratio are derived later by the math node
(M4), so this tool returns the *inputs* of those derivations:

- point metrics: the period and the same period one year earlier (for growth);
- TTM metrics: the four fiscal quarters ending at the period, where a Q4 is given as its FY
  fact plus the Q3 9-month YTD fact, and a quarter with no 3-month fact (cash flows) as its
  YTD fact plus the preceding cumulative fact;
- balance-sheet metrics: the instant at the period end and one year earlier.

Lookups match the fiscal label *and* the basis, so a 9-month YTD value is never returned as a
quarter and AMZN's trailing-twelve-month facts (basis 'fy' under a Q label) are never an FY.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Literal

from app.analytics.fmt import fmt
from app.core.config import (
    get_settings,
    load_metrics_config,
    load_universe,
    metric_concepts,
    not_meaningful,
)
from app.core.db import connect
from app.memo.schema import Evidence, QueryPlan
from app.tools.common import (
    FiscalPeriod,
    ToolError,
    as_fiscal_period,
    day_start_utc,
    latest_report,
    number_ids,
)

log = logging.getLogger(__name__)

Shape = Literal["point", "ttm", "instant", "market"]

# MetricName -> (how its inputs are shaped, base metrics in config/metrics.yaml)
METRIC_INPUTS: dict[str, tuple[Shape, tuple[str, ...]]] = {
    "revenue": ("point", ("revenue",)),
    "revenue_growth_yoy": ("point", ("revenue",)),
    "gross_margin": ("point", ("gross_profit", "revenue")),  # + cost_of_revenue if no GP
    "operating_margin": ("point", ("operating_income", "revenue")),
    "net_margin": ("point", ("net_income", "revenue")),
    "eps_diluted": ("point", ("eps_diluted",)),
    "eps_growth_yoy": ("point", ("eps_diluted",)),
    "pe_ttm": ("ttm", ("eps_diluted",)),
    "ps_ttm": ("ttm", ("revenue",)),
    "fcf_ttm": ("ttm", ("operating_cash_flow", "capex")),
    "fcf_yield": ("ttm", ("operating_cash_flow", "capex")),
    "net_cash": ("instant", ("cash", "short_term_investments", "total_debt")),
    "price": ("market", ()),
    "market_cap": ("market", ()),
}
# Used when the plan asks for the xbrl tool but names no metric (DECISIONS.md M2).
DEFAULT_METRICS = ("revenue", "net_margin", "eps_diluted")

BASE_LABELS = {
    "revenue": "Revenue",
    "cost_of_revenue": "Cost of revenue",
    "gross_profit": "Gross profit",
    "operating_income": "Operating income",
    "net_income": "Net income",
    "eps_diluted": "Diluted EPS",
    "operating_cash_flow": "Operating cash flow",
    "capex": "Capital expenditures",
    "cash": "Cash and cash equivalents",
    "short_term_investments": "Short-term investments",
    "total_debt": "Total debt",
    "shares_outstanding": "Shares outstanding",
    "net_interest_income": "Net interest income",
    "noninterest_income": "Noninterest income",
}
UNITS = {"USD": "USD", "USD/shares": "USD/share", "shares": "shares"}

_QUARTERS = ("Q1", "Q2", "Q3", "Q4")


@dataclass(frozen=True)
class Slot:
    """One fact to look up: a fiscal label plus the basis it must have."""

    fiscal_year: int
    fiscal_period: str  # Q1 | Q2 | Q3 | FY (as stored; Q4 is never stored)
    basis: str  # quarter | ytd | fy | instant

    @property
    def period_label(self) -> str:
        fp = FiscalPeriod(self.fiscal_year, self.fiscal_period)
        if self.basis == "ytd":
            return f"FY{self.fiscal_year} YTD to {self.fiscal_period}"
        if self.basis == "instant":
            return f"end of {fp.label}"
        return fp.label


@dataclass
class _Found:
    base: str
    concept: str
    slot: Slot
    row: sqlite3.Row
    roles: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- slot builders
def point_slots(p: FiscalPeriod) -> list[Slot]:
    """Duration facts for one fiscal period. Q4 = FY fact + Q3 9-month YTD (derived later)."""
    y, fp = p.fiscal_year, p.fiscal_period
    if fp == "FY":
        return [Slot(y, "FY", "fy")]
    if fp == "Q4":
        return [Slot(y, "FY", "fy"), Slot(y, "Q3", "ytd")]
    return [Slot(y, fp, "quarter")]


def instant_slot(p: FiscalPeriod) -> Slot:
    fp = "FY" if p.fiscal_period in ("Q4", "FY") else p.fiscal_period
    return Slot(p.fiscal_year, fp, "instant")


def ttm_quarters(p: FiscalPeriod) -> list[FiscalPeriod]:
    """The four fiscal quarters ending at `p` (an FY ends at its Q4), oldest first."""
    q = 4 if p.fiscal_period == "FY" else _QUARTERS.index(p.fiscal_period) + 1
    out = []
    y = p.fiscal_year
    for _ in range(4):
        out.append(FiscalPeriod(y, f"Q{q}"))
        q -= 1
        if q == 0:
            q, y = 4, y - 1
    return out[::-1]


def ytd_fallback_slots(p: FiscalPeriod) -> list[Slot]:
    """Inputs to difference a quarter out of YTD values: Q2 = 6M - Q1, Q3 = 9M - 6M."""
    y = p.fiscal_year
    if p.fiscal_period == "Q2":
        return [Slot(y, "Q2", "ytd"), Slot(y, "Q1", "quarter")]
    if p.fiscal_period == "Q3":
        return [Slot(y, "Q3", "ytd"), Slot(y, "Q2", "ytd")]
    return []


# --------------------------------------------------------------------------- lookups
_LOOKUP = """
SELECT f.*, p.url AS url FROM facts f LEFT JOIN periods p ON p.accession_no = f.accession_no
WHERE f.ticker = ? AND f.concept = ? AND f.fiscal_year = ? AND f.fiscal_period = ?
  AND f.basis = ?
ORDER BY f.period_end DESC, f.filed_date DESC LIMIT 1
"""


_HAS_LABEL = """
SELECT 1 FROM facts WHERE ticker = ? AND concept = ? AND fiscal_year = ? AND fiscal_period = ?
LIMIT 1
"""


class _Resolver:
    """Finds facts for (base metric, slot).

    The concept for a metric is the first in the profile's list that has a value for the
    requested period; every slot (prior year, TTM quarters) uses that same concept, and falls
    back down the list only for a slot that concept does not cover. Companies switch tags over
    time (COST: Revenues -> RevenueFromContract...; NVDA: MarketableSecuritiesCurrent ->
    DebtSecuritiesCurrent), and one series should not mix concepts where it can be avoided.
    """

    def __init__(self, conn: sqlite3.Connection, ticker: str, profile: str, p: FiscalPeriod):
        self.conn, self.ticker, self.profile = conn, ticker, profile
        self.anchor = (p.fiscal_year, "FY" if p.fiscal_period == "Q4" else p.fiscal_period)
        self.found: dict[tuple[str, Slot], _Found] = {}
        self._orders: dict[str, list[str]] = {}

    def concepts(self, base: str) -> list[str]:
        if base not in self._orders:
            order = metric_concepts(base, self.profile)
            for c in order:
                if self.conn.execute(_HAS_LABEL, (self.ticker, c, *self.anchor)).fetchone():
                    order = [c] + [x for x in order if x != c]
                    break
            self._orders[base] = order
        return self._orders[base]

    def get(self, base: str, slot: Slot, role: str) -> _Found | None:
        key = (base, slot)
        if key in self.found:
            hit = self.found[key]
        else:
            hit = None
            for concept in self.concepts(base):
                row = self.conn.execute(
                    _LOOKUP,
                    (self.ticker, concept, slot.fiscal_year, slot.fiscal_period, slot.basis),
                ).fetchone()
                if row is not None:
                    hit = _Found(base, concept, slot, row)
                    log.debug("xbrl %s %s %s -> %s", self.ticker, base, slot, concept)
                    break
            if hit is None:
                return None
            self.found[key] = hit
        if role not in hit.roles:
            hit.roles.append(role)
        return hit

    def point(self, base: str, p: FiscalPeriod, role: str) -> None:
        for slot in point_slots(p):
            found = self.get(base, slot, role)
            if found is None and base == "gross_profit":
                self.get("cost_of_revenue", slot, role)  # GP = revenue - cost, in the math node

    def ttm(self, base: str, p: FiscalPeriod) -> None:
        for q in ttm_quarters(p):
            if q.fiscal_period == "Q4":
                for slot in point_slots(q):
                    self.get(base, slot, "ttm")
            elif self.get(base, Slot(q.fiscal_year, q.fiscal_period, "quarter"), "ttm") is None:
                for slot in ytd_fallback_slots(q):
                    self.get(base, slot, "ttm")

    def instant(self, base: str, p: FiscalPeriod, role: str) -> None:
        self.get(base, instant_slot(p), role)


# --------------------------------------------------------------------------- evidence
def _evidence(ticker: str, f: _Found, cik: str | None) -> Evidence:
    r = f.row
    unit = UNITS.get(r["unit"], r["unit"])
    try:
        display = fmt(r["value"], unit)
    except ValueError:
        display = None
    url = r["url"]
    if not url and cik:  # the fact's filing is outside the periods window: link its folder
        url = (
            f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{r['accession_no'].replace('-', '')}/"
        )
    period = f.slot.period_label
    return Evidence(
        id="",
        kind="xbrl_fact",
        ticker=ticker,
        label=f"{BASE_LABELS.get(f.base, f.base)}, {period}",
        value=r["value"],
        unit=unit,
        display=display,
        period=period,
        as_of=day_start_utc(r["filed_date"]),
        source_name=f"SEC {r['form']}",
        citation_url=url,
        meta={
            "metric": f.base,
            "concept": f.concept,
            "basis": f.slot.basis,
            "fiscal_year": f.slot.fiscal_year,
            "fiscal_period": f.slot.fiscal_period,
            "period_start": r["period_start"] or None,
            "period_end": r["period_end"],
            "duration_days": r["duration_days"],
            "accession_no": r["accession_no"],
            "form": r["form"],
            "filed_date": r["filed_date"],
            "roles": f.roles,
        },
    )


def get_facts(
    plan: QueryPlan, period: object | None, *, conn: sqlite3.Connection | None = None
) -> list[Evidence]:
    """Reported facts for `plan.metrics` at `period` (a ResolvedPeriod, PeriodRow or None for
    the latest 10-K/10-Q). Metrics the ticker's profile marks not meaningful are skipped; a
    bank profile also returns its extra facts."""
    if not plan.ticker:
        raise ToolError("xbrl: plan has no ticker")
    ticker = plan.ticker.upper()
    own = conn is None
    if own:
        conn = connect(get_settings().FACTS_DB_PATH, read_only=True)
    try:
        p = as_fiscal_period(period)
        report = latest_report(conn, ticker)
        if p is None:
            p = FiscalPeriod(report["fiscal_year"], report["fiscal_period"])
        profile = load_universe().get(ticker, "standard")
        skip = not_meaningful(profile)
        res = _Resolver(conn, ticker, profile, p)

        for metric in plan.metrics or DEFAULT_METRICS:
            if metric in skip:
                log.info("xbrl: %s not meaningful for %s (%s)", metric, ticker, profile)
                continue
            shape, bases = METRIC_INPUTS[metric]
            for base in bases:
                if shape == "point":
                    res.point(base, p, "current")
                    res.point(base, p.year_earlier(), "prior_year")
                elif shape == "instant":
                    res.instant(base, p, "current")
                    res.instant(base, p.year_earlier(), "prior_year")
                elif shape == "ttm":
                    res.ttm(base, p)

        prof_cfg = load_metrics_config().get("profiles", {}).get(profile, {})
        for base in prof_cfg.get("extra_facts") or {}:
            res.point(base, p, "current")
            res.point(base, p.year_earlier(), "prior_year")

        out = [_evidence(ticker, f, report["cik"]) for f in res.found.values()]
    finally:
        if own:
            conn.close()
    for ev, tmp in zip(out, number_ids("xbrl", len(out)), strict=True):
        ev.id = tmp
    return out
