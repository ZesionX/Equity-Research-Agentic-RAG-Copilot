"""M1 acceptance checks against the real facts.db and Qdrant collection (run after ingestion).

pytest -m integration tests/integration/test_ingestion.py
"""

import pytest
from qdrant_client import models

from app.core.config import get_settings, load_universe, metric_concepts
from app.core.db import connect

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def s():
    return get_settings()


@pytest.fixture(scope="module")
def conn(s):
    if not s.FACTS_DB_PATH.exists():
        pytest.skip("facts.db not built; run scripts/ingest.py first")
    return connect(s.FACTS_DB_PATH, read_only=True)


def _counts(conn, ticker):
    total = conn.execute("SELECT COUNT(*) FROM facts WHERE ticker=?", (ticker,)).fetchone()[0]
    instant = conn.execute(
        "SELECT COUNT(*) FROM facts WHERE ticker=? AND basis='instant'", (ticker,)
    ).fetchone()[0]
    periods = conn.execute("SELECT COUNT(*) FROM periods WHERE ticker=?", (ticker,)).fetchone()[0]
    return total, instant, periods


def test_filtered_search_returns_only_nvda_fy2026_q3(s):
    from app.ingest.index import Embedder, get_client

    client, emb = get_client(s), Embedder(s)
    flt = models.Filter(
        must=[
            models.FieldCondition(key="ticker", match=models.MatchValue(value="NVDA")),
            models.FieldCondition(key="fiscal_year", match=models.MatchValue(value=2026)),
            models.FieldCondition(key="fiscal_period", match=models.MatchValue(value="Q3")),
        ]
    )
    for q in ["export controls risk", "data center revenue growth", "Apple iPhone sales"]:
        dense = next(iter(emb.dense.query_embed(q))).tolist()
        sp = next(iter(emb.sparse.query_embed(q)))
        res = client.query_points(
            s.QDRANT_COLLECTION,
            prefetch=[
                models.Prefetch(query=dense, using="dense", filter=flt, limit=s.PREFETCH_K),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sp.indices.tolist(), values=sp.values.tolist()
                    ),
                    using="bm25",
                    filter=flt,
                    limit=s.PREFETCH_K,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=s.PREFETCH_K,
            with_payload=True,
        )
        assert res.points, q
        got = {
            (p.payload["ticker"], p.payload["fiscal_year"], p.payload["fiscal_period"])
            for p in res.points
        }
        assert got == {("NVDA", 2026, "Q3")}, q


def test_rerun_adds_no_rows_balance_sheet_included(conn, s):
    from scripts.ingest import main

    before = _counts(conn, "NVDA")
    assert before[1] > 0  # instant (balance-sheet / cover) facts present
    assert main(["--tickers", "NVDA", "--no-index"]) == 0
    assert _counts(conn, "NVDA") == before


def test_jpm_revenue_resolves_through_bank_profile(conn):
    assert load_universe()["JPM"] == "bank"
    fy = conn.execute(
        "SELECT MAX(fiscal_year) FROM periods WHERE ticker='JPM' AND fiscal_period='FY'"
    ).fetchone()[0]
    assert fy is not None
    hit = None
    for concept in metric_concepts("revenue", "bank"):
        row = conn.execute(
            "SELECT value FROM facts WHERE ticker='JPM' AND concept=? AND fiscal_year=? "
            "AND fiscal_period='FY' AND basis='fy'",
            (concept, fy),
        ).fetchone()
        if row:
            hit = (concept, row[0])
            break
    assert hit is not None and hit[0] == "us-gaap:RevenuesNetOfInterestExpense"
    assert hit[1] > 100e9  # JPM net revenue is well over $100B a year


@pytest.mark.parametrize("ticker", sorted(load_universe()))
def test_every_ticker_has_periods_and_revenue(conn, ticker):
    total, _, periods = _counts(conn, ticker)
    assert periods >= 8 and total > 0
    profile = load_universe()[ticker]
    fy = conn.execute(
        "SELECT MAX(fiscal_year) FROM periods WHERE ticker=? AND fiscal_period='FY'", (ticker,)
    ).fetchone()[0]
    concepts = metric_concepts("revenue", profile)
    marks = ",".join("?" * len(concepts))
    row = conn.execute(
        f"SELECT COUNT(*) FROM facts WHERE ticker=? AND fiscal_year=? AND fiscal_period='FY' "
        f"AND basis='fy' AND concept IN ({marks})",
        (ticker, fy, *concepts),
    ).fetchone()
    assert row[0] > 0, f"{ticker}: no FY{fy} revenue under {concepts}"
