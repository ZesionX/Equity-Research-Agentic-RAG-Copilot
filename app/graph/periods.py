"""Period resolution for the `resolve_period` node (SPEC.md, "Node behaviour").

A fiscal-style request ("fiscal Q3 2026", "FY2025") matches the fiscal labels in `periods`; a
calendar-style one ("Q3 2025", "2024") matches by period end date: the fiscal quarter (or year)
that overlaps the calendar quarter (or year) the most. With no period, the latest 10-K/10-Q.
Q4 is resolvable: it is the 10-K's year-end quarter (the math node derives its values).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from app.graph.state import ResolvedPeriod
from app.ingest.facts import PeriodRow

QUARTER_DAYS = 91
YEAR_DAYS = 364
MIN_QUARTER_OVERLAP = 45  # days: a fiscal quarter must cover half a calendar quarter
MIN_YEAR_OVERLAP = 182

_FISCAL_WORDS = re.compile(r"\bfiscal\b|\bFY\s?'?\d{2,4}\b|\bFY\b", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    fiscal_year: int
    fiscal_period: str  # Q1 | Q2 | Q3 | Q4 | FY
    period_end: date
    accession_no: str
    form: str
    filed_date: date

    @property
    def label(self) -> str:
        if self.fiscal_period == "FY":
            return f"FY{self.fiscal_year}"
        return f"FY{self.fiscal_year} {self.fiscal_period}"

    def resolved(self) -> ResolvedPeriod:
        return ResolvedPeriod(
            fiscal_year=self.fiscal_year,
            fiscal_period=self.fiscal_period,
            period_end=self.period_end.isoformat(),
            accession_no=self.accession_no,
        )


def is_fiscal_style(question: str) -> bool:
    return bool(_FISCAL_WORDS.search(question))


# Explicit periods written in the question. Two-digit years only after "FY" or an apostrophe.
_ORD = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
_Q = r"(?:Q(?P<q1>[1-4])|(?P<q2>[1-4])Q|(?P<qw>first|second|third|fourth)\s+quarter)"
_FISCAL_OPT = r"(?:fiscal\s+(?:year\s+)?)?"
_YEAR = (
    r"(?:FY\s?'?(?P<y2>\d{2}(?:\d{2})?)"  # FY26, FY2026, FY'26
    rf"|{_FISCAL_OPT}'(?P<y3>\d{{2}})"  # '26, fiscal '26
    rf"|{_FISCAL_OPT}(?P<y4>20\d{{2}}))"  # 2026, fiscal year 2026
)
_EXPLICIT = [
    re.compile(rf"\b{_Q}\s*(?:of\s+)?{_YEAR}\b", re.IGNORECASE),  # Q3 2026, third quarter of FY26
    re.compile(rf"\b{_YEAR}\s+{_Q}\b", re.IGNORECASE),  # FY2026 Q3, fiscal 2026 Q3
    re.compile(
        r"\b(?:FY\s?'?(?P<y2>\d{2}(?:\d{2})?)|fiscal\s+(?:year\s+)?(?P<y4>20\d{2}))\b",
        re.IGNORECASE,
    ),  # FY2026, fiscal 2025 (a whole year)
]


def explicit_period(question: str) -> tuple[int, str] | None:
    """(year, "Q1".."Q4" | "FY") when the question names exactly one period in plain text,
    else None (no period, or several, as in a comparison). The year is as written: fiscal or
    calendar is decided by `resolve` from the wording."""
    text, found = question, set()
    for pattern in _EXPLICIT:
        for m in pattern.finditer(text):
            g = m.groupdict()
            raw = g.get("y2") or g.get("y3") or g.get("y4")
            year = int(raw) + (2000 if len(raw) == 2 else 0)  # type: ignore[arg-type]
            q = g.get("q1") or g.get("q2") or _ORD.get((g.get("qw") or "").lower())
            found.add((year, f"Q{q}" if q else "FY"))
        text = pattern.sub(lambda m: " " * len(m.group(0)), text)  # don't match a span twice
    return found.pop() if len(found) == 1 else None


def _reports(rows: list[PeriodRow]) -> list[PeriodRow]:
    """10-K/10-Q rows with labels, one per (fiscal_year, fiscal_period): the original filing
    is preferred over an amendment."""
    best: dict[tuple[int, str], PeriodRow] = {}
    for r in sorted(
        (r for r in rows if r.is_report and r.fiscal_year and r.fiscal_period and r.period_end),
        key=lambda r: (r.form.endswith("/A"), r.filed_date),
    ):
        best.setdefault((r.fiscal_year, r.fiscal_period), r)  # type: ignore[arg-type]
    return sorted(best.values(), key=lambda r: r.period_end)  # type: ignore[arg-type,return-value]


def _cand(r: PeriodRow, fiscal_period: str | None = None) -> Candidate:
    return Candidate(
        r.fiscal_year,  # type: ignore[arg-type]
        fiscal_period or r.fiscal_period,  # type: ignore[arg-type]
        r.period_end,  # type: ignore[arg-type]
        r.accession_no,
        r.form,
        r.filed_date,
    )


def quarters(rows: list[PeriodRow]) -> list[Candidate]:
    """Every fiscal quarter in the window, oldest first: 10-Q quarters, and each 10-K as Q4."""
    out = [_cand(r, "Q4" if r.fiscal_period == "FY" else None) for r in _reports(rows)]
    return sorted(out, key=lambda c: c.period_end)


def years(rows: list[PeriodRow]) -> list[Candidate]:
    return [_cand(r) for r in _reports(rows) if r.fiscal_period == "FY"]


def latest(rows: list[PeriodRow]) -> Candidate | None:
    reps = _reports(rows)
    return _cand(reps[-1]) if reps else None


def _overlap(a_start: date, a_end: date, b_start: date, b_end: date) -> int:
    return max(0, (min(a_end, b_end) - max(a_start, b_start)).days + 1)


def calendar_quarter(year: int, q: int) -> tuple[date, date]:
    start = date(year, 3 * (q - 1) + 1, 1)
    end = date(year + (q == 4), 1 if q == 4 else 3 * q + 1, 1) - timedelta(days=1)
    return start, end


def _by_calendar(
    rows: list[PeriodRow], year: int, fiscal_period: str
) -> tuple[Candidate | None, str]:
    if fiscal_period == "FY":
        lo, hi = date(year, 1, 1), date(year, 12, 31)
        pool, span, need = years(rows), YEAR_DAYS, MIN_YEAR_OVERLAP
        what = f"calendar {year}"
    else:
        lo, hi = calendar_quarter(year, int(fiscal_period[1]))
        pool, span, need = quarters(rows), QUARTER_DAYS, MIN_QUARTER_OVERLAP
        what = f"calendar {fiscal_period} {year} ({lo.isoformat()} to {hi.isoformat()})"
    scored = [
        (_overlap(c.period_end - timedelta(days=span - 1), c.period_end, lo, hi), c) for c in pool
    ]
    scored = [(d, c) for d, c in scored if d >= need]
    if not scored:
        return None, what
    return max(scored, key=lambda t: (t[0], t[1].period_end))[1], what


def _by_fiscal(
    rows: list[PeriodRow], year: int | None, fiscal_period: str | None
) -> tuple[Candidate | None, str]:
    fp = fiscal_period or "FY"
    if fp == "FY":
        what = f"fiscal FY{year}" if year else "the latest fiscal year"
    else:
        what = f"fiscal FY{year} {fp}" if year else f"the latest fiscal {fp}"
    pool = years(rows) if fp == "FY" else [c for c in quarters(rows) if c.fiscal_period == fp]
    if year is not None:
        pool = [c for c in pool if c.fiscal_year == year]
    return (pool[-1] if pool else None), what


def resolve(
    rows: list[PeriodRow],
    fiscal_year: int | None,
    fiscal_period: str | None,
    question: str = "",
) -> tuple[Candidate | None, list[str]]:
    """The fiscal period to answer for, and notes saying how it was chosen."""
    newest = latest(rows)
    if newest is None:
        return None, ["No 10-K/10-Q periods in the data store for this ticker."]
    if fiscal_year is None and fiscal_period is None:
        return newest, [
            f"No period named; used the latest filed report, {newest.label} "
            f"({newest.form} filed {newest.filed_date.isoformat()})."
        ]

    calendar = fiscal_year is not None and not is_fiscal_style(question)
    if calendar:
        hit, what = _by_calendar(rows, fiscal_year, fiscal_period or "FY")  # type: ignore[arg-type]
        how = "calendar dates (period end)"
    else:
        hit, what = _by_fiscal(rows, fiscal_year, fiscal_period)
        how = "fiscal labels"

    if hit is None and not calendar and fiscal_year is not None and fiscal_period in (None, "FY"):
        # Fiscal year still in progress: answer for its latest quarter.
        in_year = [c for c in quarters(rows) if c.fiscal_year == fiscal_year]
        if in_year:
            hit = in_year[-1]
            return hit, [
                f"Matched {what} by {how}: FY{fiscal_year} has no 10-K yet; "
                f"used its latest quarter, {hit.label}."
            ]
    if hit is None:
        window = quarters(rows)
        span = f"{window[0].label} to {window[-1].label}" if window else "none"
        return newest, [
            f"Requested {what} is not in the data window ({span}); used the latest filed "
            f"report, {newest.label}."
        ]
    return hit, [f"Matched {what} by {how} to {hit.label} (period end {hit.period_end})."]


def previous_quarter(rows: list[PeriodRow], period_end: str) -> Candidate | None:
    """The fiscal quarter before the one ending at `period_end` (filings_kb retry)."""
    end = date.fromisoformat(period_end)
    prior = [c for c in quarters(rows) if c.period_end < end]
    return prior[-1] if prior else None
