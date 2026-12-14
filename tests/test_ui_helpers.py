"""Pure helpers behind the Streamlit UI (timezone badge, chip panels, trace table)."""

from __future__ import annotations

from datetime import UTC, datetime

from ui import helpers as h

MKT = {
    "id": "E5",
    "kind": "market",
    "label": "Share price",
    "display": "$180.00",
    "as_of": "2026-12-10T20:59:00Z",
    "source_name": "Finnhub quote",
}


def test_as_of_badge_in_user_timezone():
    now = datetime(2026, 12, 11, 4, 0, tzinfo=UTC)  # 09:30 IST on Dec 11
    assert h.as_of_badge("2026-12-11T03:15:00+00:00", "Asia/Kolkata", now) == "as of 08:45 IST"
    # 20:59 UTC on Dec 10 is already Dec 11 in IST: no date
    assert h.as_of_badge(MKT["as_of"], "Asia/Kolkata", now) == "as of 02:29 IST"
    # not today in the user's timezone: the date is shown
    assert h.as_of_badge(MKT["as_of"], "America/New_York", now) == "as of 15:59 EST"  # 23:00 ET
    assert h.as_of_badge("2026-12-09T10:00:00Z", "Asia/Kolkata", now) == "as of Dec 9, 15:30 IST"


def test_bad_or_missing_timezone_falls_back_to_ist():
    now = datetime(2026, 12, 11, 4, 0, tzinfo=UTC)
    assert h.as_of_badge("2026-12-11T03:15:00", None, now) == "as of 08:45 IST"  # naive = UTC
    assert h.as_of_badge("2026-12-11T03:15:00Z", "Not/AZone", now) == "as of 08:45 IST"


def test_md_escapes_dollars():
    assert h.md("Revenue $57.01B vs $1.2B") == "Revenue \\$57.01B vs \\$1.2B"


def test_market_badge_only_for_market_items():
    by_id = {"E5": MKT, "E1": {"id": "E1", "kind": "xbrl_fact", "as_of": "2026-12-09T00:00:00Z"}}
    assert h.market_badge(["E1"], by_id, "Asia/Kolkata") is None
    assert h.market_badge(["E1", "E5", "E99"], by_id, "Asia/Kolkata").endswith("IST")


def test_evidence_lines_for_each_kind():
    inputs = {
        "E1": {"id": "E1", "label": "Gross profit, FY2027 Q3", "display": "$40.00B"},
        "E2": {"id": "E2", "label": "Revenue, FY2027 Q3", "display": "$57.01B"},
    }
    computed = {
        "id": "E9",
        "kind": "computed",
        "label": "Gross margin, FY2027 Q3",
        "display": "70.2%",
        "period": "FY2027 Q3",
        "as_of": "2026-12-09T00:00:00Z",
        "source_name": "Computed",
        "formula": "gross_profit[E1] / revenue[E2]",
        "inputs": ["E1", "E2"],
        "meta": {"approximate": True},
    }
    text = "\n".join(h.evidence_lines(computed, inputs, "Asia/Kolkata"))
    assert (
        "`gross_profit[E1] / revenue[E2]`" in text and "E2: Revenue, FY2027 Q3 = \\$57.01B" in text
    )
    assert "Flags: approximate" in text

    news = {
        "id": "E12",
        "kind": "news",
        "label": "Nvidia beats",
        "as_of": "2026-12-10T15:00:00Z",
        "source_name": "Reuters via Finnhub",
        "text": "Shares rose $5",
        "citation_url": "https://news.example/1",
    }
    text = "\n".join(h.evidence_lines(news, {}, "Asia/Kolkata"))
    assert "> Shares rose \\$5" in text and "[Open source](https://news.example/1)" in text
    assert "As of: 2026-12-10 20:30 IST" in text

    gap = {"id": "E13", "kind": "gap", "label": "Data gap", "as_of": "2026-12-10T00:00:00Z",
           "source_name": "gap", "text": "news: no news since the latest filing"}  # fmt: skip
    lines = h.evidence_lines(gap, {}, None)
    assert "_Data gap_" in lines and not any(x.startswith(("Source", "As of")) for x in lines)

    assert any(x.startswith("Quoted: as of") for x in h.evidence_lines(MKT, {}, None))


def test_trace_rows_offsets_sorted():
    trace = [
        {"node": "grade", "started": 105.5, "ms": 2000, "note": "42 kept"},
        {"node": "plan", "started": 100.0, "ms": 4000, "note": None},
    ]
    assert h.trace_rows(trace) == [
        {"node": "plan", "start_s": 0.0, "ms": 4000, "note": ""},
        {"node": "grade", "start_s": 5.5, "ms": 2000, "note": "42 kept"},
    ]
    assert h.trace_rows([]) == []


def test_ticker_line():
    assert h.ticker_line({"ticker": "AAPL", "period_label": None}).endswith("no filings loaded")
    row = {
        "ticker": "NVDA",
        "period_label": "FY2027 Q3",
        "form": "10-Q",
        "filed_date": "2026-12-09",
    }
    assert h.ticker_line(row) == "**NVDA**: FY2027 Q3 (10-Q, filed 2026-12-09)"
