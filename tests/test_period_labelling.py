"""Period labelling: fiscal labels come from `periods`, never from a fact's own fy/fp."""

from datetime import date

from app.ingest.facts import PeriodIndex, build_fact_rows, classify_basis, label_fact
from tests.conftest import fact

REV = "us-gaap:Revenues"
CONCEPTS = {REV, "dei:EntityCommonStockSharesOutstanding", "us-gaap:EarningsPerShareDiluted"}


def _rows(periods, facts):
    rows, stats = build_fact_rows("NVDA", facts, PeriodIndex(periods), CONCEPTS)
    return {(r[1], r[3], r[4]): r for r in rows}, stats


def test_fy_labels_come_from_periods(nvda_periods):
    rows, _ = _rows(
        nvda_periods,
        [
            fact(
                REV,
                date(2025, 1, 27),
                date(2026, 1, 25),
                215.9e9,
                "10-K",
                "K-FY2026",
                date(2026, 2, 25),
                fy=2026,
                fp="FY",
            )
        ],
    )
    r = rows[(REV, "2025-01-27", "2026-01-25")]
    assert (r[6], r[8], r[9]) == ("fy", 2026, "FY")


def test_prior_year_comparative_in_newer_10k_keeps_its_own_year(nvda_periods):
    # The FY2026 10-K repeats FY2025 revenue; company facts tag it fy=2026 (the filing's year).
    rows, _ = _rows(
        nvda_periods,
        [
            fact(
                REV,
                date(2024, 1, 29),
                date(2025, 1, 26),
                130.5e9,
                "10-K",
                "K-FY2026",
                date(2026, 2, 25),
                fy=2026,
                fp="FY",
            )
        ],
    )
    r = rows[(REV, "2024-01-29", "2025-01-26")]
    assert (r[8], r[9]) == (2025, "FY")


def test_quarter_comparative_in_newer_10q_keeps_its_own_year(nvda_periods):
    # FY2027 Q3 10-Q carries the FY2026 Q3 quarter as a comparative (tagged fy=2027).
    rows, _ = _rows(
        nvda_periods,
        [
            fact(
                REV,
                date(2025, 7, 28),
                date(2025, 10, 26),
                57.0e9,
                "10-Q",
                "Q-FY2027Q3",
                date(2026, 12, 9),
                fy=2027,
                fp="Q3",
            )
        ],
    )
    r = rows[(REV, "2025-07-28", "2025-10-26")]
    assert (r[6], r[8], r[9]) == ("quarter", 2026, "Q3")


def test_cover_dei_fact_labelled_by_its_filing(nvda_periods):
    # Shares outstanding is dated at the cover date (after period end): label via accession.
    rows, _ = _rows(
        nvda_periods,
        [
            fact(
                "dei:EntityCommonStockSharesOutstanding",
                None,
                date(2026, 11, 20),
                24.3e9,
                "10-Q",
                "Q-FY2027Q3",
                date(2026, 12, 9),
                unit="shares",
            )
        ],
    )
    r = rows[("dei:EntityCommonStockSharesOutstanding", "", "2026-11-20")]
    assert (r[6], r[8], r[9]) == ("instant", 2027, "Q3")


def test_quarter_ending_on_fiscal_year_end_is_q4(nvda_periods):
    idx = PeriodIndex(nvda_periods)
    assert label_fact(REV, date(2026, 1, 25), "quarter", "K-FY2026", idx) == (2026, "Q4")


def test_period_end_within_tolerance_matches(nvda_periods):
    idx = PeriodIndex(nvda_periods)
    assert label_fact(REV, date(2025, 10, 27), "quarter", "x", idx) == (2026, "Q3")
    assert label_fact(REV, date(2025, 11, 30), "quarter", "x", idx) is None


def test_fact_outside_window_and_other_forms_are_dropped(nvda_periods):
    rows, stats = _rows(
        nvda_periods,
        [
            fact(
                REV, date(2023, 1, 30), date(2024, 1, 28), 60.9e9, "10-K", "old", date(2024, 2, 21)
            ),
            fact(
                REV, date(2025, 1, 27), date(2026, 1, 25), 1.0, "DEF 14A", "proxy", date(2026, 5, 1)
            ),
        ],
    )
    assert rows == {}
    assert (stats.unlabelled, stats.wrong_form) == (1, 1)


def test_unit_normalised_and_8k_rows_never_label_facts(nvda_periods):
    idx = PeriodIndex(nvda_periods)
    assert "8K-Q3" not in idx.by_accession
    rows, _ = _rows(
        nvda_periods,
        [
            fact(
                "us-gaap:EarningsPerShareDiluted",
                date(2026, 7, 27),
                date(2026, 10, 25),
                2.70,
                "10-Q",
                "Q-FY2027Q3",
                date(2026, 12, 9),
                unit="USD per share",
            )
        ],
    )
    assert rows[("us-gaap:EarningsPerShareDiluted", "2026-07-27", "2026-10-25")][2] == "USD/shares"


def test_classify_basis_edges():
    d = date(2025, 1, 1)
    assert classify_basis(None, d) == (None, "instant")
    assert classify_basis(date(2024, 10, 3), d)[1] == "quarter"  # 90 days
    assert classify_basis(date(2024, 9, 23), d)[1] == "quarter"  # 100 days
    assert classify_basis(date(2024, 9, 22), d)[1] == "ytd"  # 101 days
    assert classify_basis(date(2024, 4, 6), d)[1] == "ytd"  # 270 days (9M)
    assert classify_basis(date(2024, 1, 17), d)[1] == "fy"  # 350 days
    assert classify_basis(date(2023, 12, 18), d)[1] == "fy"  # 380 days (53-week year)


def test_latest_before_for_8k_labels(nvda_periods):
    idx = PeriodIndex(nvda_periods)
    row = idx.latest_before(date(2026, 11, 17), 75)  # Q3 FY2027 press release
    assert row is not None and row.label == "FY2027 Q3"
    assert idx.latest_before(date(2026, 9, 1), 75) is None  # previous period ended >75 days ago
