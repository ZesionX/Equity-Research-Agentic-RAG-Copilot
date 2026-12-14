"""Metric recipes (SPEC.md, "Recipes" and "Quarter and TTM rules").

`run(plan, period, evidence, ...)` turns each requested metric into a fixed recipe of
`mathlib` functions over the graded evidence and returns new `computed` evidence items (each
listing its input evidence IDs and its formula) plus gap lines for metrics it could not compute.
No LLM chooses or runs math.

Inputs are the xbrl tool's facts, found by (base metric, fiscal year, stored fiscal period,
basis), and the market tool's "Share price" / "Market cap" items:

- A quarter is its `quarter` fact; failing that it is differenced out of YTD facts
  (Q2 = 6M - Q1, Q3 = 9M - 6M). Q4 is always derived: FY - 9-month YTD, period
  "FY2026 Q4 (derived)". Derived diluted EPS is approximate (`meta.approximate`).
- TTM to a Q4 or FY is the FY fact itself; otherwise the sum of the four quarters.
- A derived point value (Q4, a differenced quarter, gross profit from cost of revenue) is
  emitted as its own computed item so the writer can cite it; a TTM sum is one item whose
  formula spells out every input.
- A missing input skips the metric with a gap line; a metric the profile marks not
  meaningful becomes a gap line too. `net_cash` counts missing short-term investments as 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.analytics import mathlib
from app.analytics.fmt import fmt
from app.analytics.mathlib import MathError
from app.memo.schema import Evidence, QueryPlan
from app.tools.common import FiscalPeriod, as_fiscal_period
from app.tools.xbrl import BASE_LABELS, DEFAULT_METRICS, METRIC_INPUTS, ttm_quarters

SOURCE = "Computed from cited evidence"

METRIC_LABELS = {
    "revenue": "Revenue",
    "revenue_growth_yoy": "Revenue growth (YoY)",
    "gross_margin": "Gross margin",
    "operating_margin": "Operating margin",
    "net_margin": "Net margin",
    "eps_diluted": "Diluted EPS",
    "eps_growth_yoy": "Diluted EPS growth (YoY)",
    "pe_ttm": "P/E (TTM)",
    "ps_ttm": "P/S (TTM)",
    "fcf_ttm": "Free cash flow (TTM)",
    "fcf_yield": "FCF yield (TTM)",
    "net_cash": "Net cash",
    "price": "Share price",
    "market_cap": "Market cap",
}
PROFILE_PLURALS = {"bank": "banks"}
MARKET_LABELS = {"price": "Share price", "market_cap": "Market cap"}
APPROX_NOTE = "Approximate: derived per-share figures ignore changes in share count."


class Missing(Exception):
    """An input the recipe needs is not in the evidence; the message names it."""


@dataclass
class Val:
    """An intermediate value: full precision, the evidence it came from, how it was made."""

    value: float
    ids: list[str]
    expr: str
    period: str
    as_of: datetime
    derived: bool = False
    approximate: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class Result:
    computed: list[Evidence]
    gaps: list[str]


def _label(metric: str) -> str:
    return BASE_LABELS.get(metric, METRIC_LABELS.get(metric, metric))


def _stored(p: FiscalPeriod) -> str:
    return "FY" if p.fiscal_period in ("Q4", "FY") else p.fiscal_period


def _period_text(p: FiscalPeriod, derived: bool) -> str:
    return f"{p.label} (derived)" if derived else p.label


class Recipes:
    def __init__(
        self,
        ticker: str,
        period: FiscalPeriod,
        evidence: list[Evidence],
        start_id: int,
        skip: Iterable[str] = (),
        profile: str = "standard",
    ):
        self.ticker, self.p, self.profile = ticker, period, profile
        self.skip = set(skip)
        self.next_id = start_id
        self.facts: dict[tuple[str, int, str, str], Evidence] = {}
        self.market: dict[str, Evidence] = {}
        for ev in evidence:
            if ev.kind == "xbrl_fact" and ev.value is not None:
                m = ev.meta
                key = (
                    m.get("metric"),
                    m.get("fiscal_year"),
                    m.get("fiscal_period"),
                    m.get("basis"),
                )
                self.facts.setdefault(key, ev)  # type: ignore[arg-type]
            elif ev.kind == "market" and ev.value is not None:
                self.market.setdefault(ev.label, ev)
        self.out: list[Evidence] = []
        self.gaps: list[str] = []
        self.done: dict[str, str | None] = {}  # metric -> computed id (None: not computed)
        self.emitted: dict[tuple[str, str], str] = {}  # (metric, period) -> id

    # ------------------------------------------------------------------ inputs
    def fact(self, metric: str, fy: int, fp: str, basis: str) -> Val | None:
        ev = self.facts.get((metric, fy, fp, basis))
        if ev is None or ev.value is None:
            return None
        return Val(ev.value, [ev.id], f"{metric}[{ev.id}]", ev.period or "", ev.as_of)

    def _combine(self, op, label_metric: str, a: Val, b: Val, sym: str, p: FiscalPeriod) -> Val:
        return Val(
            op(a.value, b.value),
            a.ids + b.ids,
            f"({a.expr} {sym} {b.expr})",
            _period_text(p, True),
            max(a.as_of, b.as_of),
            derived=True,
            approximate=a.approximate or b.approximate or label_metric == "eps_diluted",
            notes=a.notes + b.notes,
        )

    def point(self, metric: str, p: FiscalPeriod) -> Val:
        """The metric's value for one fiscal quarter or year (Missing if it cannot be had)."""
        y, fp = p.fiscal_year, p.fiscal_period
        if fp == "FY":
            v = self.fact(metric, y, "FY", "fy")
        elif fp == "Q4":
            fy, ytd = self.fact(metric, y, "FY", "fy"), self.fact(metric, y, "Q3", "ytd")
            v = None
            if fy and ytd:
                v = self._combine(mathlib.derive_q4, metric, fy, ytd, "-", p)
                v.notes.append("Q4 = full year (10-K) minus nine-month YTD (Q3 10-Q).")
        else:
            v = self.fact(metric, y, fp, "quarter")
            if v is None and fp in ("Q2", "Q3"):
                later = self.fact(metric, y, fp, "ytd")
                earlier = (
                    self.fact(metric, y, "Q1", "quarter")
                    if fp == "Q2"
                    else self.fact(metric, y, "Q2", "ytd")
                )
                if later and earlier:
                    v = self._combine(mathlib.difference, metric, later, earlier, "-", p)
                    v.notes.append(f"{fp} differenced from year-to-date values.")
        if v is None and metric == "gross_profit":
            rev, cost = self.point("revenue", p), self.point("cost_of_revenue", p)
            v = self._combine(mathlib.difference, "gross_profit", rev, cost, "-", p)
            v.derived = True
            v.period = _period_text(p, rev.derived or cost.derived)
            v.notes.append("Gross profit = revenue - cost of revenue (not reported).")
        if v is None:
            raise Missing(f"{_label(metric)} for {p.label} unavailable")
        if v.approximate and APPROX_NOTE not in v.notes:
            v.notes.append(APPROX_NOTE)
        return v

    def ttm(self, metric: str, per_quarter=None) -> Val:
        """Trailing twelve months to the requested period. `per_quarter(p)` builds one
        quarter's value (default: `point(metric, p)`)."""
        build = per_quarter or (lambda q: self.point(metric, q))
        window = f"TTM to {self.p.label}"
        if self.p.fiscal_period in ("Q4", "FY"):
            v = build(FiscalPeriod(self.p.fiscal_year, "FY"))
            return Val(v.value, v.ids, v.expr, window, v.as_of, v.derived, v.approximate, v.notes)
        qs = [build(q) for q in ttm_quarters(self.p)]
        notes = list(dict.fromkeys(n for q in qs for n in q.notes))
        return Val(
            mathlib.ttm([q.value for q in qs]),
            [i for q in qs for i in q.ids],
            " + ".join(q.expr for q in qs),
            window,
            max(q.as_of for q in qs),
            derived=True,
            approximate=any(q.approximate for q in qs),
            notes=notes,
        )

    def fcf_quarter(self, q: FiscalPeriod) -> Val:
        ocf, capex = self.point("operating_cash_flow", q), self.point("capex", q)
        v = self._combine(mathlib.free_cash_flow, "fcf", ocf, capex, "-", q)
        v.expr = f"({ocf.expr} - |{capex.expr}|)"
        v.period = _period_text(q, ocf.derived or capex.derived)
        return v

    def market_val(self, metric: str) -> Val:
        ev = self.market.get(MARKET_LABELS[metric])
        if ev is None or ev.value is None:
            raise Missing(f"{METRIC_LABELS[metric].lower()} unavailable")
        return Val(ev.value, [ev.id], f"{metric}[{ev.id}]", "", ev.as_of)

    # ------------------------------------------------------------------ outputs
    def emit(self, metric: str, label: str, v: Val, value: float | None, unit: str, **meta) -> str:
        eid = f"E{self.next_id}"
        self.next_id += 1
        notes = list(v.notes)
        if meta.get("reason"):
            notes.append(meta["reason"])
        self.out.append(
            Evidence(
                id=eid,
                kind="computed",
                ticker=self.ticker,
                label=label,
                value=value,
                unit=unit,
                display=fmt(value, unit),
                period=v.period,
                as_of=v.as_of,
                source_name=SOURCE,
                text=" ".join(notes) or None,
                inputs=list(dict.fromkeys(v.ids)),
                formula=v.expr,
                meta={
                    "metric": metric,
                    "anchor": self.p.label,
                    "window": meta.pop("window", "current"),
                    "derived": v.derived,
                    "approximate": v.approximate,
                    **meta,
                },
            )
        )
        return eid

    def ref(self, metric: str, v: Val, window: str) -> Val:
        """A value to build on: a direct fact as is; a derived one emitted first, then cited."""
        if not v.derived:
            return v
        key = (metric, v.period)
        if key not in self.emitted:
            unit = "USD/share" if metric == "eps_diluted" else "USD"
            label = f"{_label(metric)}, {v.period}"
            self.emitted[key] = self.emit(metric, label, v, v.value, unit, window=window)
        eid = self.emitted[key]
        return Val(v.value, [eid], f"{metric}[{eid}]", v.period, v.as_of, False, v.approximate)

    def metric(self, name: str) -> str | None:
        """Compute one metric (once); its computed id, or None (a gap line was added, or the
        figure is a reported fact / market item the writer cites directly)."""
        if name in self.done:
            return self.done[name]
        self.done[name] = None
        label = METRIC_LABELS[name]
        if name in self.skip:
            who = PROFILE_PLURALS.get(self.profile, f"{self.profile}-profile companies")
            self.gaps.append(f"{label} is not meaningful for {who}.")
            return None
        try:
            self.done[name] = getattr(self, f"_m_{name}")(label)
        except Missing as e:
            self.gaps.append(f"{label} not computed: {e}")
        except MathError as e:
            self.gaps.append(f"{label} not computed: {e}")
        return self.done[name]

    def _point_metric(self, base: str) -> str | None:
        v = self.point(base, self.p)
        if not v.derived:
            return None  # the reported fact is the answer
        return self.ref(base, v, "current").ids[0]

    def _growth(self, name: str, base: str, label: str) -> str:
        cur = self.ref(base, self.point(base, self.p), "current")
        prior_p = self.p.year_earlier()
        prior = self.ref(base, self.point(base, prior_p), "prior_year")
        v = Val(
            mathlib.pct_change(cur.value, prior.value),
            cur.ids + prior.ids,
            f"pct_change({cur.expr}, {prior.expr})",
            self.p.label,
            max(cur.as_of, prior.as_of),
            approximate=cur.approximate or prior.approximate,
        )
        if v.approximate:
            v.notes.append(APPROX_NOTE)
        return self.emit(name, f"{label}, {self.p.label} vs {prior_p.label}", v, v.value, "pct")

    def _margin(self, name: str, base: str, label: str) -> str:
        num = self.ref(base, self.point(base, self.p), "current")
        rev = self.ref("revenue", self.point("revenue", self.p), "current")
        v = Val(
            mathlib.margin(num.value, rev.value),
            num.ids + rev.ids,
            f"{num.expr} / {rev.expr}",
            self.p.label,
            max(num.as_of, rev.as_of),
        )
        return self.emit(name, f"{label}, {self.p.label}", v, v.value, "pct")

    def _ttm_item(self, metric: str, label: str, v: Val, unit: str) -> Val:
        """Emit a TTM sum (or cite the FY fact) and return a Val that refers to it."""
        if not v.derived:
            return v
        name = metric if metric.endswith("_ttm") else f"{metric}_ttm"
        key = (name, v.period)
        if key not in self.emitted:
            self.emitted[key] = self.emit(
                name, f"{label}, {v.period}", v, v.value, unit, window="ttm"
            )
        eid = self.emitted[key]
        return Val(v.value, [eid], f"{name}[{eid}]", v.period, v.as_of, False, v.approximate)

    def _multiple(
        self, name: str, label: str, num: Val, den: Val, unit: str, pct: bool = False
    ) -> str:
        fn = mathlib.ratio_pct if pct else mathlib.ratio
        value = fn(num.value, den.value)
        v = Val(
            0.0,
            num.ids + den.ids,
            f"{num.expr} / {den.expr}" + (" * 100" if pct else ""),
            f"TTM to {self.p.label}",
            max(num.as_of, den.as_of),
            approximate=num.approximate or den.approximate,
        )
        if v.approximate:
            v.notes.append(APPROX_NOTE)
        reason = "n/m: denominator not positive." if value is None else None
        return self.emit(name, f"{label}, {v.period}", v, value, unit, window="ttm", reason=reason)

    # one method per metric -------------------------------------------------
    def _m_revenue(self, label: str) -> str | None:
        return self._point_metric("revenue")

    def _m_eps_diluted(self, label: str) -> str | None:
        return self._point_metric("eps_diluted")

    def _m_revenue_growth_yoy(self, label: str) -> str:
        return self._growth("revenue_growth_yoy", "revenue", label)

    def _m_eps_growth_yoy(self, label: str) -> str:
        return self._growth("eps_growth_yoy", "eps_diluted", label)

    def _m_gross_margin(self, label: str) -> str:
        return self._margin("gross_margin", "gross_profit", label)

    def _m_operating_margin(self, label: str) -> str:
        return self._margin("operating_margin", "operating_income", label)

    def _m_net_margin(self, label: str) -> str:
        return self._margin("net_margin", "net_income", label)

    def _m_pe_ttm(self, label: str) -> str:
        price = self.market_val("price")
        eps = self._ttm_item(
            "eps_diluted", "Diluted EPS (TTM)", self.ttm("eps_diluted"), "USD/share"
        )
        return self._multiple("pe_ttm", label, price, eps, "x")

    def _m_ps_ttm(self, label: str) -> str:
        cap = self.market_val("market_cap")
        rev = self._ttm_item("revenue", "Revenue (TTM)", self.ttm("revenue"), "USD")
        return self._multiple("ps_ttm", label, cap, rev, "x")

    def _fcf_ttm_val(self) -> Val:
        return self.ttm("fcf", per_quarter=self.fcf_quarter)

    def _m_fcf_ttm(self, label: str) -> str:
        v = self._fcf_ttm_val()
        v.derived = True  # FCF is never a reported fact
        return self._ttm_item("fcf_ttm", label, v, "USD").ids[0]

    def _m_fcf_yield(self, label: str) -> str:
        cap = self.market_val("market_cap")
        fcf_id = self.metric("fcf_ttm")
        if fcf_id is None:
            raise Missing("free cash flow (TTM) unavailable")
        fcf_ev = next(e for e in self.out if e.id == fcf_id)
        fcf = Val(fcf_ev.value or 0.0, [fcf_id], f"fcf_ttm[{fcf_id}]", "", fcf_ev.as_of)
        return self._multiple("fcf_yield", label, fcf, cap, "pct", pct=True)

    def _m_net_cash(self, label: str) -> str:
        y, fp = self.p.fiscal_year, _stored(self.p)
        cash = self.fact("cash", y, fp, "instant")
        debt = self.fact("total_debt", y, fp, "instant")
        sti = self.fact("short_term_investments", y, fp, "instant")
        where = f"end of {self.p.label}"
        if cash is None:
            raise Missing(f"cash at {where} unavailable")
        if debt is None:
            raise Missing(f"total debt at {where} unavailable")
        notes = []
        if sti is None:
            notes.append("No short-term investments reported; counted as 0.")
            sti = Val(0.0, [], "0", "", cash.as_of)
        v = Val(
            mathlib.net_cash(cash.value, sti.value, debt.value),
            cash.ids + sti.ids + debt.ids,
            f"{cash.expr} + {sti.expr} - {debt.expr}",
            where,
            max(cash.as_of, sti.as_of, debt.as_of),
            notes=notes,
        )
        return self.emit("net_cash", f"{label}, {where}", v, v.value, "USD")

    def _m_price(self, label: str) -> None:
        self.market_val("price")  # passed through; a gap line if missing

    def _m_market_cap(self, label: str) -> None:
        self.market_val("market_cap")


def requested_metrics(plan: QueryPlan) -> list[str]:
    if plan.metrics:
        return list(dict.fromkeys(plan.metrics))
    return list(DEFAULT_METRICS) if "xbrl" in plan.tools else []


def run(
    plan: QueryPlan,
    period: object,
    evidence: list[Evidence],
    *,
    skip: Iterable[str] = (),
    profile: str = "standard",
) -> Result:
    """Computed evidence (IDs continue after `evidence`) and gap lines for the plan's metrics."""
    p = as_fiscal_period(period)
    assert plan.ticker and p is not None
    r = Recipes(plan.ticker, p, evidence, len(evidence) + 1, skip, profile)
    for m in requested_metrics(plan):
        if m in METRIC_INPUTS:
            r.metric(m)
    return Result(r.out, r.gaps)


def gap_evidence(lines: list[str], ticker: str, start_id: int) -> list[Evidence]:
    """Gap lines as citable evidence, so a `contradictions_gaps` claim can point at one."""
    now = datetime.now(UTC)
    return [
        Evidence(
            id=f"E{start_id + i}",
            kind="gap",
            ticker=ticker,
            label="Data gap",
            as_of=now,
            source_name="Pipeline check",
            text=line,
        )
        for i, line in enumerate(lines)
    ]
