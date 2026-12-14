"""`periods` and `facts` tables (SPEC.md, ingestion steps 2 and 3).

Pure logic, no network: edgar.py fetches, this module labels and writes. Fiscal labels come only
from `periods` rows, never from a fact's own fy/fp (those describe the filing that reported it).
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.core.db import UPSERT_FACT, UPSERT_PERIOD

FACT_FORMS = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A"})
# edgartools unit names -> the SEC/DDL spelling
UNIT_MAP = {"USD per share": "USD/shares", "USD/share": "USD/shares"}
# A fact whose period_end is off a filing's DocumentPeriodEndDate by at most this many days
# still matches it (52/53-week filers occasionally tag a cover date a day or two apart).
MATCH_TOLERANCE_DAYS = 7


@dataclass(frozen=True)
class PeriodRow:
    accession_no: str
    ticker: str
    cik: str
    form: str
    fiscal_year: int | None
    fiscal_period: str | None  # Q1 | Q2 | Q3 | FY; None for 8-K
    period_end: date | None
    filed_date: date
    url: str

    @property
    def is_report(self) -> bool:
        return self.form in FACT_FORMS

    @property
    def label(self) -> str:
        """'FY2026 Q3' or 'FY2026'; '' when unlabelled."""
        if self.fiscal_year is None or self.fiscal_period is None:
            return ""
        if self.fiscal_period == "FY":
            return f"FY{self.fiscal_year}"
        return f"FY{self.fiscal_year} {self.fiscal_period}"


@dataclass
class FactStats:
    kept: int = 0
    wrong_form: int = 0
    unlabelled: int = 0
    not_numeric: int = 0
    by_concept: dict[str, int] = field(default_factory=dict)


def normalize_fiscal_period(form: str, raw: str | None) -> str | None:
    """Cover-tag DocumentFiscalPeriodFocus -> Q1|Q2|Q3|FY. A 10-K is always FY."""
    if form.startswith("10-K"):
        return "FY"
    raw = (raw or "").strip().upper()
    return raw if raw in {"Q1", "Q2", "Q3"} else None


def classify_basis(period_start: date | None, period_end: date) -> tuple[int | None, str]:
    """(duration_days, basis). 80-100 days = quarter, 350-380 = fy, other durations = ytd."""
    if period_start is None:
        return None, "instant"
    days = (period_end - period_start).days
    if 80 <= days <= 100:
        return days, "quarter"
    if 350 <= days <= 380:
        return days, "fy"
    return days, "ytd"


class PeriodIndex:
    """Lookup of a ticker's 10-K/10-Q period rows by period end date and by accession number."""

    def __init__(self, rows: Iterable[PeriodRow]):
        reports = [r for r in rows if r.is_report and r.period_end and r.fiscal_year]
        # Prefer the original over an amendment, then the earliest filed, for a shared period end.
        reports.sort(key=lambda r: (r.form.endswith("/A"), r.filed_date))
        self.by_end: dict[date, PeriodRow] = {}
        for r in reports:
            self.by_end.setdefault(r.period_end, r)  # type: ignore[arg-type]
        self.by_accession = {r.accession_no: r for r in reports}
        self.ends = sorted(self.by_end)

    def match_end(self, period_end: date) -> PeriodRow | None:
        hit = self.by_end.get(period_end)
        if hit:
            return hit
        near = [e for e in self.ends if abs((e - period_end).days) <= MATCH_TOLERANCE_DAYS]
        if not near:
            return None
        return self.by_end[min(near, key=lambda e: abs((e - period_end).days))]

    def latest_before(self, day: date, max_gap_days: int) -> PeriodRow | None:
        """Latest period ending on or before `day`, if it ended at most max_gap_days earlier."""
        prior = [e for e in self.ends if e <= day and (day - e).days <= max_gap_days]
        return self.by_end[max(prior)] if prior else None


def label_fact(
    concept: str, period_end: date, basis: str, accession_no: str, idx: PeriodIndex
) -> tuple[int, str] | None:
    """Fiscal (year, period) for a fact, from `periods` only; None if no filing period matches.

    Cover-page dei facts (shares outstanding) are dated at the cover date, after period end,
    so they take the label of the filing that reported them. A quarter-length fact ending on a
    fiscal year end is Q4 (rarely reported; Q4 is normally derived in the math node).
    """
    if concept.startswith("dei:"):
        row = idx.by_accession.get(accession_no)
    else:
        row = idx.match_end(period_end)
    if row is None or row.fiscal_year is None or row.fiscal_period is None:
        return None
    if row.fiscal_period == "FY" and basis == "quarter":
        return row.fiscal_year, "Q4"
    return row.fiscal_year, row.fiscal_period


def _as_date(v: Any) -> date | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, date):
        return v
    text = str(v).strip()
    if not text or text in {"NaT", "None", "nan"}:
        return None
    return date.fromisoformat(text[:10])


def build_fact_rows(
    ticker: str,
    raw_facts: Iterable[Mapping[str, Any]],
    idx: PeriodIndex,
    concepts: set[str],
) -> tuple[list[tuple], FactStats]:
    """Turn company-facts records into UPSERT_FACT parameter tuples.

    Each record needs: concept, unit, period_start, period_end, numeric_value, form_type,
    accession, filing_date (edgartools `to_dataframe(include_metadata=True)` columns).
    """
    stats = FactStats()
    rows: list[tuple] = []
    for f in raw_facts:
        concept = f["concept"]
        if concept not in concepts:
            continue
        if f["form_type"] not in FACT_FORMS:
            stats.wrong_form += 1
            continue
        value = f["numeric_value"]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            stats.not_numeric += 1
            continue
        end = _as_date(f["period_end"])
        filed = _as_date(f["filing_date"])
        if end is None or filed is None:
            stats.not_numeric += 1
            continue
        start = _as_date(f["period_start"])
        duration, basis = classify_basis(start, end)
        label = label_fact(concept, end, basis, f["accession"], idx)
        if label is None:
            stats.unlabelled += 1
            continue
        unit = UNIT_MAP.get(f["unit"], f["unit"])
        rows.append(
            (
                ticker,
                concept,
                unit,
                start.isoformat() if start else "",  # '' for instant, never NULL
                end.isoformat(),
                duration,
                basis,
                float(value),
                label[0],
                label[1],
                f["form_type"],
                f["accession"],
                filed.isoformat(),
            )
        )
        stats.kept += 1
        stats.by_concept[concept] = stats.by_concept.get(concept, 0) + 1
    return rows, stats


def write_periods(conn: sqlite3.Connection, rows: Iterable[PeriodRow]) -> int:
    n = 0
    for r in rows:
        end = r.period_end.isoformat() if r.period_end else None
        params = (r.accession_no, r.ticker, r.cik, r.form, r.fiscal_year, r.fiscal_period, end)
        conn.execute(UPSERT_PERIOD, (*params, r.filed_date.isoformat(), r.url))
        n += 1
    conn.commit()
    return n


def write_facts(conn: sqlite3.Connection, rows: Iterable[tuple]) -> None:
    conn.executemany(UPSERT_FACT, rows)
    conn.commit()


def load_periods(conn: sqlite3.Connection, ticker: str) -> list[PeriodRow]:
    out = []
    for r in conn.execute("SELECT * FROM periods WHERE ticker = ?", (ticker,)):
        out.append(
            PeriodRow(
                accession_no=r["accession_no"],
                ticker=r["ticker"],
                cik=r["cik"],
                form=r["form"],
                fiscal_year=r["fiscal_year"],
                fiscal_period=r["fiscal_period"],
                period_end=_as_date(r["period_end"]),
                filed_date=date.fromisoformat(r["filed_date"]),
                url=r["url"],
            )
        )
    return out


def concepts_from_config(metrics_cfg: Mapping[str, Any]) -> set[str]:
    """Every concept named in metrics.yaml: standard list plus all profiles' overrides/extras."""
    out: set[str] = set()
    for concepts in metrics_cfg.get("standard", {}).values():
        out.update(concepts)
    for prof in metrics_cfg.get("profiles", {}).values():
        for key in ("overrides", "extra_facts"):
            for concepts in (prof.get(key) or {}).values():
                out.update(concepts)
    return out
