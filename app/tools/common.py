"""Helpers shared by the tools: errors, period handling, temporary evidence IDs, truncation."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

REPORT_FORMS = ("10-K", "10-K/A", "10-Q", "10-Q/A")
FISCAL_PERIODS = ("Q1", "Q2", "Q3", "Q4", "FY")
TEXT_MAX_CHARS = 800  # Evidence.text limit (SPEC.md, Evidence)


class ToolError(RuntimeError):
    """A tool could not produce evidence. The graph node records it in `errors` (hard rule 5)."""


@dataclass(frozen=True)
class FiscalPeriod:
    """A fiscal label. Q4 is a valid request (derived later); FY is the full year."""

    fiscal_year: int
    fiscal_period: str  # Q1 | Q2 | Q3 | Q4 | FY

    def __post_init__(self) -> None:
        if self.fiscal_period not in FISCAL_PERIODS:
            raise ValueError(f"bad fiscal_period {self.fiscal_period!r}")

    @property
    def label(self) -> str:
        if self.fiscal_period == "FY":
            return f"FY{self.fiscal_year}"
        return f"FY{self.fiscal_year} {self.fiscal_period}"

    def year_earlier(self) -> FiscalPeriod:
        return FiscalPeriod(self.fiscal_year - 1, self.fiscal_period)


def as_fiscal_period(period: Any) -> FiscalPeriod | None:
    """Accept a graph ResolvedPeriod (dict), a PeriodRow, a FiscalPeriod, or None."""
    if period is None:
        return None
    if isinstance(period, FiscalPeriod):
        return period
    if isinstance(period, Mapping):
        fy, fp = period.get("fiscal_year"), period.get("fiscal_period")
    else:
        fy, fp = getattr(period, "fiscal_year", None), getattr(period, "fiscal_period", None)
    if fy is None or fp is None:
        return None
    return FiscalPeriod(int(fy), str(fp))


def latest_report(conn: sqlite3.Connection, ticker: str, form_prefix: str = "10-") -> sqlite3.Row:
    """Latest 10-K/10-Q (or only 10-K with form_prefix='10-K') row in `periods` by period end."""
    forms = [f for f in REPORT_FORMS if f.startswith(form_prefix)]
    row = conn.execute(
        f"SELECT * FROM periods WHERE ticker=? AND form IN ({','.join('?' * len(forms))}) "
        "AND fiscal_year IS NOT NULL ORDER BY period_end DESC, filed_date DESC LIMIT 1",
        (ticker, *forms),
    ).fetchone()
    if row is None:
        raise ToolError(f"no {form_prefix} filings for {ticker} in periods")
    return row


def latest_filed(conn: sqlite3.Connection, ticker: str) -> date:
    """Filed date of the latest 10-K/10-Q: the news cut-off (SPEC.md, `news`)."""
    row = conn.execute(
        f"SELECT MAX(filed_date) FROM periods WHERE ticker=? "
        f"AND form IN ({','.join('?' * len(REPORT_FORMS))})",
        (ticker, *REPORT_FORMS),
    ).fetchone()
    if row is None or row[0] is None:
        raise ToolError(f"no 10-K/10-Q filings for {ticker} in periods")
    return date.fromisoformat(row[0])


def day_start_utc(d: date | str) -> datetime:
    """A filing date as a timezone-aware datetime (filings carry a date, not a time)."""
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def truncate(text: str, limit: int = TEXT_MAX_CHARS) -> str:
    """Cut to at most `limit` chars at a word boundary, marking the cut with an ellipsis."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,;:") + "…"


def number_ids(prefix: str, n: int) -> list[str]:
    """Temporary evidence IDs ("xbrl-1", ...). `grade` replaces them with E1..En."""
    return [f"{prefix}-{i}" for i in range(1, n + 1)]
