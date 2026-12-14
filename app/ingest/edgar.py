"""SEC access via edgartools: filing discovery, cover tags, company facts (SPEC.md, step 1).

All SEC calls go through this module. edgartools throttles to SEC fair-access limits and caches
/Archives downloads on disk; EDGAR_LOCAL_DATA_DIR puts that cache under data/cache/edgar.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

from app.core.config import get_settings
from app.ingest.facts import PeriodRow, _as_date, normalize_fiscal_period

# Must be set before edgar is imported: edgartools reads it at import time for its HTTP cache.
os.environ.setdefault("EDGAR_LOCAL_DATA_DIR", str(get_settings().CACHE_DIR / "edgar"))

import httpx  # noqa: E402
import httpx2  # noqa: E402  (edgartools' HTTP client is the httpx2 fork, with its own exceptions)
from edgar import Company, set_identity  # noqa: E402
from tenacity import (  # noqa: E402
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = logging.getLogger(__name__)

REPORT_FORMS = ["10-K", "10-K/A", "10-Q", "10-Q/A"]
N_FISCAL_YEARS = 2
# An 8-K Item 2.02 reports the fiscal period that ended at most this many days before it was
# filed. Used to label 8-K chunks and to leave out 8-Ks that report the cutoff year itself.
EIGHT_K_MAX_GAP_DAYS = 75

sec_retry = retry(
    retry=retry_if_exception_type(
        (
            httpx.TransportError,
            httpx.HTTPStatusError,
            httpx2.TransportError,
            httpx2.HTTPStatusError,
            OSError,
        )
    ),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)

_identity_set = False


def init_sec() -> None:
    """Set the SEC User-Agent identity once (the SEC requires name + email)."""
    global _identity_set
    if _identity_set:
        return
    s = get_settings()
    if not s.sec_identity_ok():
        raise RuntimeError("Set SEC_IDENTITY in .env to 'Your Name you@email' first")
    set_identity(s.SEC_IDENTITY)
    _identity_set = True


class FilingLike(Protocol):
    form: str
    filing_date: Any
    report_date: Any
    accession_no: str


def report_date(f: Any) -> date | None:
    """Period end from the filing index (reportDate), else the filed date.

    Never reads `period_of_report`: when the index has no reportDate, edgartools downloads the
    whole submission to find it, and SEC answers some old filings with an HTML error page.
    """
    return _as_date(getattr(f, "report_date", None)) or _as_date(f.filing_date)


def select_window(
    reports: Sequence[FilingLike], eight_ks: Sequence[FilingLike], n_years: int = N_FISCAL_YEARS
) -> tuple[list[FilingLike], list[FilingLike], date | None]:
    """Pick the last `n_years` fiscal years of 10-K/10-Q filings (amendments included) plus the
    current year to date, and the 8-Ks filed in the same window.

    Cutoff = period end of the (n_years+1)-th latest original 10-K; keep reports whose period
    ends after it. 8-Ks filed within EIGHT_K_MAX_GAP_DAYS of the cutoff report the cutoff year
    itself and are left out. With fewer 10-Ks than that, keep everything.
    Returns (reports, 8-Ks, cutoff).
    """
    tenk_ends = sorted(
        {d for f in reports if f.form == "10-K" and (d := report_date(f))}, reverse=True
    )
    cutoff = tenk_ends[n_years] if len(tenk_ends) > n_years else None

    def after(d: Any, gap: int = 0) -> bool:
        d = _as_date(d)
        return d is not None and (cutoff is None or (d - cutoff).days > gap)

    keep = [f for f in reports if after(report_date(f))]
    eks = [f for f in eight_ks if after(f.filing_date, EIGHT_K_MAX_GAP_DAYS)]
    return keep, eks, cutoff


@dataclass
class Discovery:
    ticker: str
    cik: str  # zero-padded to 10 digits
    company: Any
    reports: list[Any]
    earnings_8ks: list[Any]
    cutoff: date | None


def _is_earnings_8k(f: Any) -> bool:
    return "2.02" in [i.strip() for i in str(getattr(f, "items", "") or "").split(",")]


@sec_retry
def discover(ticker: str) -> Discovery:
    init_sec()
    co = Company(ticker)
    reports = list(co.get_filings(form=REPORT_FORMS))
    eight_ks = [f for f in co.get_filings(form="8-K") if _is_earnings_8k(f)]
    keep, eks, cutoff = select_window(reports, eight_ks)
    return Discovery(ticker, str(co.cik).zfill(10), co, keep, eks, cutoff)


def filing_url(f: Any) -> str:
    """Primary document URL, built from the index (no extra request)."""
    acc = f.accession_no.replace("-", "")
    doc = getattr(f, "primary_document", None)
    base = f"https://www.sec.gov/Archives/edgar/data/{int(f.cik)}/{acc}"
    return f"{base}/{doc}" if doc else f"{base}/{f.accession_no}-index.html"


@sec_retry
def cover_period_row(ticker: str, cik: str, f: Any) -> PeriodRow | None:
    """periods row from a 10-K/10-Q's cover tags (DocumentFiscalYearFocus, DocumentFiscal-
    PeriodFocus, DocumentPeriodEndDate via xbrl().entity_info). None without XBRL cover data."""
    x = f.xbrl()
    info = getattr(x, "entity_info", None) if x is not None else None
    if not info or not info.get("fiscal_year"):
        log.warning("%s %s %s: no XBRL cover tags; skipped", ticker, f.form, f.accession_no)
        return None
    return PeriodRow(
        accession_no=f.accession_no,
        ticker=ticker,
        cik=cik,
        form=f.form,
        fiscal_year=int(info["fiscal_year"]),
        fiscal_period=normalize_fiscal_period(f.form, info.get("fiscal_period")),
        period_end=_as_date(info.get("document_period_end_date")) or report_date(f),
        filed_date=_as_date(f.filing_date),  # type: ignore[arg-type]
        url=filing_url(f),
    )


def eight_k_row(ticker: str, cik: str, f: Any) -> PeriodRow:
    """periods row for an 8-K: fiscal fields stay null (SPEC DDL)."""
    return PeriodRow(
        accession_no=f.accession_no,
        ticker=ticker,
        cik=cik,
        form="8-K",
        fiscal_year=None,
        fiscal_period=None,
        period_end=None,
        filed_date=_as_date(f.filing_date),  # type: ignore[arg-type]
        url=filing_url(f),
    )


@sec_retry
def company_fact_records(company: Any, concepts: Iterable[str]) -> list[dict[str, Any]]:
    """Company-facts records (one per fact per reporting filing) for the given concepts."""
    init_sec()
    df = company.get_facts().to_dataframe(include_metadata=True)
    df = df[df["concept"].isin(set(concepts))]
    cols = [
        "concept",
        "unit",
        "period_start",
        "period_end",
        "numeric_value",
        "form_type",
        "accession",
        "filing_date",
    ]
    return df[cols].to_dict("records")


@sec_retry
def filing_obj(f: Any) -> Any:
    """Parsed filing (TenK / TenQ / EightK) for section extraction."""
    return f.obj()
