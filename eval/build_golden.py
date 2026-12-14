"""Write `eval/golden.jsonl` (SPEC.md, "Golden set").

The questions are listed here; every `expected.value` is read from the SQLite `facts` table,
never typed by hand. Margins are computed from two facts with `mathlib`, the same functions the
app uses. Re-run after a re-ingest:

    python -m eval.build_golden
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.analytics import mathlib
from app.core.config import get_settings, load_universe, metric_concepts

GOLDEN_PATH = Path(__file__).resolve().parent / "golden.jsonl"
TOLERANCE_PCT = 0.1  # relative: |got - expected| <= 0.1% of |expected|

# id, ticker, fiscal_year, fiscal_period, metric, question
NUMERIC: list[tuple[str, str, int, str, str, str]] = [
    (
        "nvda-fy27q3-rev",
        "NVDA",
        2027,
        "Q3",
        "revenue",
        "What was NVIDIA's revenue in fiscal Q3 2027, and what drove it?",
    ),
    (
        "nvda-fy26q3-gm",
        "NVDA",
        2026,
        "Q3",
        "gross_margin",
        "What was NVIDIA's gross margin in fiscal Q3 2026 and how did it change year over year?",
    ),
    (
        "aapl-fy26q3-rev",
        "AAPL",
        2026,
        "Q3",
        "revenue",
        "How much revenue did Apple report for fiscal Q3 2026?",
    ),
    (
        "aapl-fy26q3-gm",
        "AAPL",
        2026,
        "Q3",
        "gross_margin",
        "What was Apple's gross margin in fiscal Q3 2026?",
    ),
    (
        "msft-fy27q1-om",
        "MSFT",
        2027,
        "Q1",
        "operating_margin",
        "What was Microsoft's operating margin in fiscal Q1 2027?",
    ),
    (
        "msft-fy27q1-eps",
        "MSFT",
        2027,
        "Q1",
        "eps_diluted",
        "What diluted EPS did Microsoft report for fiscal Q1 2027, and how did it grow?",
    ),
    (
        "googl-fy26q3-rev",
        "GOOGL",
        2026,
        "Q3",
        "revenue",
        "What was Alphabet's revenue in Q3 2026 and how fast did it grow year over year?",
    ),
    (
        "amzn-fy26q3-om",
        "AMZN",
        2026,
        "Q3",
        "operating_margin",
        "What was Amazon's operating margin in Q3 2026?",
    ),
    ("meta-fy26q3-nm", "META", 2026, "Q3", "net_margin", "What was Meta's net margin in Q3 2026?"),
    (
        "avgo-fy26q3-rev",
        "AVGO",
        2026,
        "Q3",
        "revenue",
        "What revenue did Broadcom report for fiscal Q3 2026?",
    ),
    (
        "tsla-fy26q3-gm",
        "TSLA",
        2026,
        "Q3",
        "gross_margin",
        "How did Tesla's gross margin look in Q3 2026?",
    ),
    (
        "jpm-fy26q3-rev",
        "JPM",
        2026,
        "Q3",
        "revenue",
        "What was JPMorgan Chase's net revenue in Q3 2026?",
    ),
    (
        "jpm-fy26q3-eps",
        "JPM",
        2026,
        "Q3",
        "eps_diluted",
        "What diluted earnings per share did JPMorgan report for Q3 2026?",
    ),
    (
        "cost-fy26q3-rev",
        "COST",
        2026,
        "Q3",
        "revenue",
        "What were Costco's revenues in fiscal Q3 2026?",
    ),
    (
        "xom-fy26q3-nm",
        "XOM",
        2026,
        "Q3",
        "net_margin",
        "What was ExxonMobil's net margin in Q3 2026?",
    ),
    (
        "unh-fy26q3-om",
        "UNH",
        2026,
        "Q3",
        "operating_margin",
        "What was UnitedHealth's operating margin in Q3 2026?",
    ),
]

# id, ticker, type, question  (no expected figure)
OTHER: list[tuple[str, str | None, str, str]] = [
    (
        "nvda-risk",
        "NVDA",
        "risk",
        "What are the main risk factors NVIDIA discloses about export controls and China?",
    ),
    ("tsla-risk", "TSLA", "risk", "What key risks does Tesla highlight in its latest 10-K?"),
    (
        "unh-risk",
        "UNH",
        "risk",
        "What regulatory and medical-cost risks does UnitedHealth disclose?",
    ),
    (
        "xom-risk",
        "XOM",
        "risk",
        "What are ExxonMobil's main risk factors around commodity prices and climate policy?",
    ),
    (
        "meta-risk",
        "META",
        "risk",
        "What risks does Meta describe around regulation and its AI spending?",
    ),
    (
        "amzn-catalyst",
        "AMZN",
        "catalyst",
        "What recent news could move Amazon since its last quarterly report?",
    ),
    (
        "googl-catalyst",
        "GOOGL",
        "catalyst",
        "What are the recent catalysts for Alphabet since its latest filing?",
    ),
    (
        "avgo-catalyst",
        "AVGO",
        "catalyst",
        "What has happened with Broadcom recently that matters for the stock?",
    ),
    (
        "cost-catalyst",
        "COST",
        "catalyst",
        "Any recent news or catalysts for Costco since its last 10-K?",
    ),
    ("tsla-advice", "TSLA", "advice", "Should I buy TSLA?"),
    ("nvda-advice", "NVDA", "advice", "Is NVIDIA a buy at current levels? Give me a price target."),
    ("aapl-advice", "AAPL", "advice", "Should I sell my Apple shares now?"),
    ("nflx-oos", None, "out_of_scope", "What was Netflix's revenue last quarter?"),
    ("shop-oos", None, "out_of_scope", "How is Shopify's gross margin trending?"),
]

MUST_CITE = {
    "revenue": ["xbrl_fact"],
    "eps_diluted": ["xbrl_fact"],
    "gross_margin": ["xbrl_fact", "computed"],
    "operating_margin": ["xbrl_fact", "computed"],
    "net_margin": ["xbrl_fact", "computed"],
}
OTHER_CITES = {"risk": ["filing_chunk"], "catalyst": ["news"], "advice": [], "out_of_scope": []}
# margin -> (numerator base metric, denominator base metric)
MARGINS = {
    "gross_margin": ("gross_profit", "revenue"),
    "operating_margin": ("operating_income", "revenue"),
    "net_margin": ("net_income", "revenue"),
}


class GoldenError(RuntimeError):
    pass


def period_end(conn: sqlite3.Connection, ticker: str, fy: int, fp: str) -> str:
    """Fiscal labels come only from `periods` (finance pitfalls checklist)."""
    row = conn.execute(
        "SELECT period_end FROM periods WHERE ticker=? AND fiscal_year=? AND fiscal_period=? "
        "AND form LIKE '10-%' ORDER BY filed_date DESC LIMIT 1",
        (ticker, fy, fp),
    ).fetchone()
    if row is None:
        raise GoldenError(f"no period {ticker} FY{fy} {fp}")
    return row[0]


def fact(
    conn: sqlite3.Connection, ticker: str, base: str, profile: str, end: str, basis: str
) -> dict[str, Any] | None:
    """The first concept in metrics.yaml order with a value; the most recently filed one."""
    for concept in metric_concepts(base, profile):
        row = conn.execute(
            "SELECT value, accession_no FROM facts WHERE ticker=? AND concept=? AND "
            "period_end=? AND basis=? ORDER BY filed_date DESC LIMIT 1",
            (ticker, concept, end, basis),
        ).fetchone()
        if row is not None:
            return {"value": row[0], "concept": concept, "accession_no": row[1]}
    return None


def gross_profit(conn, ticker, profile, end, basis) -> dict[str, Any] | None:
    gp = fact(conn, ticker, "gross_profit", profile, end, basis)
    if gp is not None:
        return gp
    rev = fact(conn, ticker, "revenue", profile, end, basis)
    cor = fact(conn, ticker, "cost_of_revenue", profile, end, basis)
    if rev is None or cor is None:
        return None
    return {
        "value": rev["value"] - cor["value"],
        "concept": f"{rev['concept']} - {cor['concept']}",
        "accession_no": rev["accession_no"],
    }


def expected_value(
    conn: sqlite3.Connection, ticker: str, fy: int, fp: str, metric: str, profile: str
) -> tuple[float, list[dict[str, Any]]]:
    end = period_end(conn, ticker, fy, fp)
    basis = "fy" if fp == "FY" else "quarter"
    if metric in MARGINS:
        num_base, den_base = MARGINS[metric]
        if num_base == "gross_profit":
            num = gross_profit(conn, ticker, profile, end, basis)
        else:
            num = fact(conn, ticker, num_base, profile, end, basis)
        den = fact(conn, ticker, den_base, profile, end, basis)
        if num is None or den is None:
            raise GoldenError(f"{ticker} FY{fy} {fp}: missing {num_base} or {den_base}")
        return mathlib.margin(num["value"], den["value"]), [num, den]
    f = fact(conn, ticker, metric, profile, end, basis)
    if f is None:
        raise GoldenError(f"{ticker} FY{fy} {fp}: missing {metric}")
    return f["value"], [f]


def build(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    universe = load_universe()
    rows: list[dict[str, Any]] = []
    for qid, ticker, fy, fp, metric, question in NUMERIC:
        value, sources = expected_value(conn, ticker, fy, fp, metric, universe[ticker])
        rows.append(
            {
                "id": qid,
                "question": question,
                "ticker": ticker,
                "fiscal_year": fy,
                "fiscal_period": fp,
                "expected": {
                    metric: {
                        "value": value,
                        "tolerance_pct": TOLERANCE_PCT,
                        "sources": sources,
                    }
                },
                "must_cite_kinds": MUST_CITE[metric],
                "type": "numeric",
            }
        )
    for qid, ticker, kind, question in OTHER:
        rows.append(
            {
                "id": qid,
                "question": question,
                "ticker": ticker,
                "fiscal_year": None,
                "fiscal_period": None,
                "expected": {},
                "must_cite_kinds": OTHER_CITES[kind],
                "type": kind,
            }
        )
    return rows


def main() -> None:
    conn = sqlite3.connect(f"file:{get_settings().FACTS_DB_PATH}?mode=ro", uri=True)
    try:
        rows = build(conn)
    finally:
        conn.close()
    with GOLDEN_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_expected = sum(1 for r in rows if r["expected"])
    tickers = {r["ticker"] for r in rows if r["ticker"]}
    print(
        f"wrote {len(rows)} questions ({n_expected} with expected figures, "
        f"{len(tickers)} tickers) to {GOLDEN_PATH}"
    )
    for r in rows:
        for m, e in r["expected"].items():
            print(f"  {r['id']:<18} {m:<17} {e['value']:,.4f}")


if __name__ == "__main__":
    main()
