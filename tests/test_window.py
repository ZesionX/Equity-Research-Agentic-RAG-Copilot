"""Filing window: last 2 fiscal years of 10-K/10-Q (amendments included) + current year to date."""

from dataclasses import dataclass

from app.ingest.edgar import _is_earnings_8k, select_window


@dataclass
class F:
    form: str
    report_date: str
    filing_date: str
    accession_no: str = ""
    items: str = ""


def test_window_keeps_two_fiscal_years_plus_current():
    reports = [
        F("10-K", "2024-01-28", "2024-02-21"),  # 3rd latest 10-K: cutoff
        F("10-Q", "2024-10-27", "2024-11-20"),
        F("10-K", "2025-01-26", "2025-02-26"),
        F("10-Q", "2025-10-26", "2025-11-19"),
        F("10-K/A", "2025-01-26", "2025-05-01"),
        F("10-K", "2026-01-25", "2026-02-25"),
        F("10-Q", "2026-10-25", "2026-12-09"),
    ]
    eks = [F("8-K", "", "2024-02-21"), F("8-K", "", "2024-05-22"), F("8-K", "", "2026-11-17")]
    keep, ek, cutoff = select_window(reports, eks)
    assert str(cutoff) == "2024-01-28"
    assert [(f.form, f.report_date) for f in keep] == [
        ("10-Q", "2024-10-27"),
        ("10-K", "2025-01-26"),
        ("10-Q", "2025-10-26"),
        ("10-K/A", "2025-01-26"),
        ("10-K", "2026-01-25"),
        ("10-Q", "2026-10-25"),
    ]
    assert [f.filing_date for f in ek] == ["2024-05-22", "2026-11-17"]


def test_window_keeps_everything_with_few_10ks():
    reports = [F("10-K", "2026-01-25", "2026-02-25"), F("10-Q", "2026-10-25", "2026-12-09")]
    keep, _, cutoff = select_window(reports, [])
    assert cutoff is None and len(keep) == 2


def test_missing_report_date_falls_back_to_filed_date():
    # Old filings can lack reportDate in the index; never fetch the submission to find it.
    reports = [
        F("10-K", "", "2021-02-24"),
        F("10-K", "2024-12-31", "2025-02-19"),
        F("10-K", "2025-12-31", "2026-02-18"),
        F("10-Q", "2026-09-30", "2026-11-03"),
    ]
    keep, _, cutoff = select_window(reports, [])
    assert str(cutoff) == "2021-02-24"
    assert len(keep) == 3


def test_earnings_8k_detected_from_index_items():
    assert _is_earnings_8k(F("8-K", "", "", items="2.02,9.01"))
    assert not _is_earnings_8k(F("8-K", "", "", items="5.02,9.01"))
    assert not _is_earnings_8k(F("8-K", "", "", items="12.02"))
