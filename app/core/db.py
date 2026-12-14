"""SQLite connections and DDL (SPEC.md, "SQLite DDL").

facts.db is built offline by ingestion and read-only at runtime; audit.db is written at runtime.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

FACTS_DDL = """
CREATE TABLE IF NOT EXISTS periods (
  accession_no  TEXT PRIMARY KEY,
  ticker        TEXT NOT NULL,
  cik           TEXT NOT NULL,
  form          TEXT NOT NULL,          -- 10-K, 10-Q, 10-K/A, 10-Q/A, 8-K
  fiscal_year   INTEGER,
  fiscal_period TEXT,                   -- Q1 | Q2 | Q3 | FY (null for 8-K)
  period_end    DATE,
  filed_date    DATE NOT NULL,
  url           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
  ticker        TEXT NOT NULL,
  concept       TEXT NOT NULL,          -- e.g. us-gaap:Revenues
  unit          TEXT NOT NULL,          -- USD, USD/shares, shares
  period_start  TEXT NOT NULL DEFAULT '',  -- '' for instant facts, never NULL (NULLs are
                                           -- distinct in a primary key and let duplicates in)
  period_end    DATE NOT NULL,
  duration_days INTEGER,                -- null for instant facts
  basis         TEXT NOT NULL,          -- quarter | fy | ytd | instant
  value         REAL NOT NULL,
  fiscal_year   INTEGER,
  fiscal_period TEXT,
  form          TEXT NOT NULL,
  accession_no  TEXT NOT NULL,
  filed_date    DATE NOT NULL,
  PRIMARY KEY (ticker, concept, unit, period_start, period_end)
);
CREATE INDEX IF NOT EXISTS ix_facts_lookup
  ON facts (ticker, concept, fiscal_year, fiscal_period, basis);
-- Not in SPEC.md DDL: which filings are fully indexed in Qdrant, so re-runs skip them.
CREATE TABLE IF NOT EXISTS ingest_log (
  accession_no  TEXT PRIMARY KEY,
  n_chunks      INTEGER NOT NULL,
  collection    TEXT NOT NULL,
  indexed_at    TIMESTAMP NOT NULL
);
"""

AUDIT_DDL = """
CREATE TABLE IF NOT EXISTS market_cache (
  key TEXT PRIMARY KEY, payload TEXT NOT NULL, as_of TIMESTAMP NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TIMESTAMP NOT NULL,
  question TEXT NOT NULL,
  plan_json TEXT, evidence_json TEXT, memo_json TEXT, verifier_json TEXT,
  models_json TEXT,
  latency_ms INTEGER, status TEXT
);
"""

# The only way facts are written: newest filing wins, re-runs add no rows.
UPSERT_FACT = """
INSERT INTO facts (ticker, concept, unit, period_start, period_end, duration_days, basis,
                   value, fiscal_year, fiscal_period, form, accession_no, filed_date)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (ticker, concept, unit, period_start, period_end) DO UPDATE SET
  duration_days = excluded.duration_days, basis = excluded.basis, value = excluded.value,
  fiscal_year = excluded.fiscal_year, fiscal_period = excluded.fiscal_period,
  form = excluded.form, accession_no = excluded.accession_no, filed_date = excluded.filed_date
WHERE excluded.filed_date >= facts.filed_date
"""

UPSERT_PERIOD = """
INSERT INTO periods (accession_no, ticker, cik, form, fiscal_year, fiscal_period, period_end,
                     filed_date, url)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (accession_no) DO UPDATE SET
  ticker = excluded.ticker, cik = excluded.cik, form = excluded.form,
  fiscal_year = excluded.fiscal_year, fiscal_period = excluded.fiscal_period,
  period_end = excluded.period_end, filed_date = excluded.filed_date, url = excluded.url
"""


def connect(path: Path | str, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with Row access. read_only opens the file in mode=ro."""
    if read_only:
        conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    else:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_facts_db(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    conn.executescript(FACTS_DDL)
    return conn


def init_audit_db(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    conn.executescript(AUDIT_DDL)
    return conn
