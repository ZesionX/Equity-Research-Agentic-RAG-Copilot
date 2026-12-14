"""Deterministic math registry (SPEC.md, "Deterministic math registry").

Hard rule 3: all arithmetic in the app runs here. Functions are pure; a result that would be
undefined or misleading raises `MathError` (the recipe turns it into a gap line), except
`ratio`, which returns None for a non-positive denominator (shown as "n/m").
"""

from __future__ import annotations

import math

MILLION = 1_000_000


class MathError(ValueError):
    """Raised when a result would be undefined or misleading."""


def _finite(*values: float) -> None:
    for v in values:
        if v is None or not math.isfinite(v):
            raise MathError(f"input not a finite number: {v!r}")


def from_millions(value_m: float) -> float:
    """Provider figures quoted in millions (Finnhub shares, market cap) -> base units."""
    return value_m * MILLION


def market_cap(price: float, shares: float) -> float:
    """Market capitalisation from a live price and a share count (both base units)."""
    if price <= 0 or shares <= 0:
        raise MathError("price and shares must be positive")
    return price * shares


def pct_change(current: float, prior: float) -> float:
    """Percent change; the prior's sign is ignored so a loss narrowing reads as positive."""
    _finite(current, prior)
    if prior == 0:
        raise MathError("prior is zero")
    return (current - prior) / abs(prior) * 100


def margin(numerator: float, revenue: float) -> float:
    _finite(numerator, revenue)
    if revenue <= 0:
        raise MathError("revenue not positive")
    return numerator / revenue * 100


def ttm(quarters: list[float]) -> float:
    if len(quarters) != 4:
        raise MathError("need exactly 4 quarters")
    _finite(*quarters)
    return sum(quarters)


def derive_q4(full_year: float, nine_month_ytd: float) -> float:
    """Q4 = FY (10-K) - 9-month YTD (Q3 10-Q)."""
    _finite(full_year, nine_month_ytd)
    return full_year - nine_month_ytd


def difference(later: float, earlier: float) -> float:
    """A single quarter out of cumulative values (Q3 = 9M - 6M), or gross profit out of
    revenue and cost of revenue."""
    _finite(later, earlier)
    return later - earlier


def ratio(numerator: float, denominator: float) -> float | None:
    """Returns None (shown as 'n/m') when the denominator is not positive."""
    _finite(numerator, denominator)
    return None if denominator <= 0 else numerator / denominator


def ratio_pct(numerator: float, denominator: float) -> float | None:
    """`ratio` as a percentage (FCF yield); None when the denominator is not positive."""
    r = ratio(numerator, denominator)
    return None if r is None else r * 100


def free_cash_flow(operating_cash_flow: float, capex: float) -> float:
    """Capex is subtracted whatever sign it is reported with (filers tag payments positive)."""
    _finite(operating_cash_flow, capex)
    return operating_cash_flow - abs(capex)


def net_cash(cash: float, short_term_investments: float, total_debt: float) -> float:
    """cash + short-term investments - total debt (callers pass 0 for an item not reported)."""
    _finite(cash, short_term_investments, total_debt)
    return cash + short_term_investments - total_debt
