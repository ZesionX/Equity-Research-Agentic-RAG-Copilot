"""Basis filter and the facts upsert (newest filing wins, re-runs add no rows)."""

from datetime import date

import pytest

from app.core.db import init_facts_db
from app.ingest.facts import PeriodIndex, build_fact_rows, load_periods, write_facts, write_periods
from tests.conftest import fact

REV = "us-gaap:Revenues"
SHARES = "dei:EntityCommonStockSharesOutstanding"


@pytest.fixture
def conn(nvda_periods):
    c = init_facts_db(":memory:")
    write_periods(c, nvda_periods)
    return c


def _write(conn, facts):
    idx = PeriodIndex(load_periods(conn, "NVDA"))
    rows, _ = build_fact_rows("NVDA", facts, idx, {REV, SHARES})
    write_facts(conn, rows)


def _count(conn):
    return conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]


def test_10q_with_3m_and_9m_returns_only_3m_as_quarter(conn):
    _write(
        conn,
        [
            fact(
                REV,
                date(2026, 7, 27),
                date(2026, 10, 25),
                115.8e9,
                "10-Q",
                "Q-FY2027Q3",
                date(2026, 12, 9),
            ),
            fact(
                REV,
                date(2026, 1, 26),
                date(2026, 10, 25),
                293.7e9,
                "10-Q",
                "Q-FY2027Q3",
                date(2026, 12, 9),
            ),
        ],
    )
    got = conn.execute(
        "SELECT value, basis FROM facts WHERE ticker='NVDA' AND concept=? AND fiscal_year=2027 "
        "AND fiscal_period='Q3' AND basis='quarter'",
        (REV,),
    ).fetchall()
    assert [tuple(r) for r in got] == [(115.8e9, "quarter")]
    ytd = conn.execute("SELECT basis, duration_days FROM facts WHERE value=293.7e9").fetchone()
    assert tuple(ytd) == ("ytd", 272)


def test_rerun_adds_no_rows_including_instant_facts(conn):
    facts = [
        fact(
            REV,
            date(2025, 7, 28),
            date(2025, 10, 26),
            57.0e9,
            "10-Q",
            "Q-FY2026Q3",
            date(2025, 11, 19),
        ),
        fact(
            SHARES,
            None,
            date(2026, 11, 20),
            24.3e9,
            "10-Q",
            "Q-FY2027Q3",
            date(2026, 12, 9),
            unit="shares",
        ),
    ]
    _write(conn, facts)
    _write(conn, facts)
    assert _count(conn) == 2
    assert (
        conn.execute("SELECT period_start FROM facts WHERE concept=?", (SHARES,)).fetchone()[0]
        == ""
    )


def test_newest_filing_wins_and_older_never_overwrites(conn):
    q = (date(2025, 7, 28), date(2025, 10, 26))
    _write(conn, [fact(REV, *q, 57.0e9, "10-Q", "Q-FY2026Q3", date(2025, 11, 19))])
    # Restated in a later filing
    _write(conn, [fact(REV, *q, 57.1e9, "10-Q", "Q-FY2027Q3", date(2026, 12, 9))])
    # An older filing re-ingested afterwards must not win
    _write(conn, [fact(REV, *q, 57.0e9, "10-Q", "Q-FY2026Q3", date(2025, 11, 19))])
    r = conn.execute("SELECT value, accession_no FROM facts WHERE concept=?", (REV,)).fetchone()
    assert tuple(r) == (57.1e9, "Q-FY2027Q3")
    assert _count(conn) == 1


def test_periods_upsert_is_idempotent(conn, nvda_periods):
    write_periods(conn, nvda_periods)
    assert conn.execute("SELECT COUNT(*) FROM periods").fetchone()[0] == len(nvda_periods)
