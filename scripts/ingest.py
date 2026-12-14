"""Offline ingestion: EDGAR -> periods + facts (SQLite) -> sections -> chunks -> Qdrant.

    python scripts/ingest.py --tickers NVDA AAPL      # default: every ticker in universe.yaml
    python scripts/ingest.py --no-index               # SQLite only, skip Qdrant

Idempotent: known periods rows skip their XBRL fetch, facts go through the upsert, and filings
already fully indexed (ingest_log count == Qdrant count) are skipped.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings, load_metrics_config, load_universe  # noqa: E402
from app.core.db import init_facts_db  # noqa: E402
from app.ingest import edgar  # noqa: E402
from app.ingest.facts import (  # noqa: E402
    PeriodIndex,
    build_fact_rows,
    concepts_from_config,
    load_periods,
    write_facts,
    write_periods,
)
from app.ingest.sections import (  # noqa: E402
    HFTokenizer,
    build_chunks,
    extract_ex991,
    extract_sections,
    find_tokenizer_json,
)

log = logging.getLogger("ingest")


def already_indexed(conn, client, collection: str, acc: str) -> bool:
    from app.ingest.index import count_accession

    row = conn.execute(
        "SELECT n_chunks FROM ingest_log WHERE accession_no = ? AND collection = ?",
        (acc, collection),
    ).fetchone()
    return row is not None and count_accession(client, collection, acc) == row["n_chunks"]


def mark_indexed(conn, collection: str, acc: str, n: int) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO ingest_log (accession_no, n_chunks, collection, indexed_at) "
        "VALUES (?, ?, ?, ?)",
        (acc, n, collection, datetime.now(UTC).isoformat(timespec="seconds")),
    )
    conn.commit()


def index_filing(ctx, row, sections, notes, label_row) -> int:
    from app.ingest.index import delete_accession, upsert_chunks

    chunks = build_chunks(
        sections,
        ticker=row.ticker,
        cik=row.cik,
        form=row.form,
        fiscal_year=label_row.fiscal_year,
        fiscal_period=label_row.fiscal_period,
        filed_date=row.filed_date.isoformat(),
        accession_no=row.accession_no,
        url=row.url,
        tok=ctx["tok"],
    )
    delete_accession(ctx["client"], ctx["collection"], row.accession_no)  # drop stale chunk IDs
    n = upsert_chunks(ctx["client"], ctx["collection"], chunks, ctx["embedder"])
    mark_indexed(ctx["conn"], ctx["collection"], row.accession_no, n)
    secs = ", ".join(f"{s.code}" for s in sections) or "none"
    log.info(
        "  %s %-6s %-10s %3d chunks [%s]%s",
        row.accession_no,
        row.form,
        label_row.fiscal_period and f"FY{label_row.fiscal_year} {label_row.fiscal_period}",
        n,
        secs,
        f"  notes: {'; '.join(notes)}" if notes else "",
    )
    return n


def ingest_ticker(ticker: str, ctx: dict, concepts: set[str], do_index: bool) -> dict:
    conn = ctx["conn"]
    t0 = time.perf_counter()
    disc = edgar.discover(ticker)
    log.info(
        "%s cik=%s: %d reports, %d earnings 8-Ks in window (cutoff %s)",
        ticker,
        disc.cik,
        len(disc.reports),
        len(disc.earnings_8ks),
        disc.cutoff,
    )

    # Step 2: periods (cover tags fetched only for filings not seen before)
    known = {p.accession_no for p in load_periods(conn, ticker)}
    new_rows = []
    for f in disc.reports:
        if f.accession_no not in known and (r := edgar.cover_period_row(ticker, disc.cik, f)):
            new_rows.append(r)
    for f in disc.earnings_8ks:
        if f.accession_no not in known:
            new_rows.append(edgar.eight_k_row(ticker, disc.cik, f))
    write_periods(conn, new_rows)
    periods = load_periods(conn, ticker)
    by_acc = {p.accession_no: p for p in periods}
    idx = PeriodIndex(periods)

    # Step 3: facts
    records = edgar.company_fact_records(disc.company, concepts)
    rows, stats = build_fact_rows(ticker, records, idx, concepts)
    write_facts(conn, rows)
    log.info(
        "%s facts: %d kept, %d unlabelled (outside window), %d other forms; %d concepts",
        ticker,
        stats.kept,
        stats.unlabelled,
        stats.wrong_form,
        len(stats.by_concept),
    )

    failures: list[str] = []
    n_chunks = skipped = 0
    if do_index:
        # Steps 4-6: sections -> chunks -> Qdrant
        for f in disc.reports:
            row = by_acc.get(f.accession_no)
            if row is None:
                continue
            if already_indexed(conn, ctx["client"], ctx["collection"], f.accession_no):
                skipped += 1
                continue
            try:
                sections, notes = extract_sections(edgar.filing_obj(f), f.form)
                n_chunks += index_filing(ctx, row, sections, notes, row)
            except Exception as e:  # one bad filing must not stop the run
                failures.append(f"{f.accession_no} {f.form}: {type(e).__name__}: {e}")
        for f in disc.earnings_8ks:
            row = by_acc.get(f.accession_no)
            if row is None:
                continue
            label_row = idx.latest_before(row.filed_date, edgar.EIGHT_K_MAX_GAP_DAYS)
            if label_row is None:
                log.info(
                    "  %s 8-K: no fiscal period within %d days; skipped",
                    f.accession_no,
                    edgar.EIGHT_K_MAX_GAP_DAYS,
                )
                continue
            if already_indexed(conn, ctx["client"], ctx["collection"], f.accession_no):
                skipped += 1
                continue
            try:
                sections, notes = extract_ex991(f)
                n_chunks += index_filing(ctx, row, sections, notes, label_row)
            except Exception as e:
                failures.append(f"{f.accession_no} 8-K: {type(e).__name__}: {e}")
    for fl in failures:
        log.error("  FAILED %s", fl)
    log.info(
        "%s done in %.0fs: %d new periods, %d chunks indexed, %d filings already indexed",
        ticker,
        time.perf_counter() - t0,
        len(new_rows),
        n_chunks,
        skipped,
    )
    return {"failures": failures}


def main(argv: list[str] | None = None) -> int:
    universe = load_universe()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=list(universe), type=str.upper)
    ap.add_argument("--no-index", action="store_true", help="build SQLite tables only")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "edgar", "fastembed"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    unknown = [t for t in args.tickers if t not in universe]
    if unknown:
        log.error("Not in config/universe.yaml: %s", ", ".join(unknown))
        return 2

    s = get_settings()
    conn = init_facts_db(s.FACTS_DB_PATH)
    ctx: dict = {"conn": conn, "collection": s.QDRANT_COLLECTION}
    if not args.no_index:
        from app.ingest.index import Embedder, ensure_collection, get_client

        ctx["client"] = get_client(s)
        ensure_collection(ctx["client"], s.QDRANT_COLLECTION, s.DENSE_DIM)
        ctx["embedder"] = Embedder(s)
        tj = find_tokenizer_json(s.CACHE_DIR / "models", s.DENSE_MODEL)
        if tj is None:
            log.error("tokenizer.json for %s not found under %s", s.DENSE_MODEL, s.CACHE_DIR)
            return 1
        ctx["tok"] = HFTokenizer(tj)

    concepts = concepts_from_config(load_metrics_config())
    failed: dict[str, list[str]] = {}
    for t in args.tickers:
        try:
            res = ingest_ticker(t, ctx, concepts, not args.no_index)
            if res["failures"]:
                failed[t] = res["failures"]
        except Exception as e:
            log.exception("%s: ingestion failed", t)
            failed[t] = [f"{type(e).__name__}: {e}"]

    # Summary
    log.info("\n=== Summary ===")
    if not args.no_index:
        from app.ingest.index import counts_by

        for t in args.tickers:
            parts = [
                f"{form}={counts_by(ctx['client'], s.QDRANT_COLLECTION, t, form)}"
                for form in ("10-K", "10-Q", "8-K", "10-K/A", "10-Q/A")
            ]
            log.info("chunks %-5s %s", t, "  ".join(parts))
    n_periods = conn.execute("SELECT COUNT(*) FROM periods").fetchone()[0]
    n_facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    log.info("periods rows: %d | facts rows: %d", n_periods, n_facts)
    if failed:
        log.error("Failures: %s", {k: len(v) for k, v in failed.items()})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
