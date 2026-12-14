"""Qdrant filter: with two tickers and two quarters, a filtered hybrid search never returns a
chunk with the wrong ticker or period. Runs against qdrant-client's in-memory local mode."""

import random

import pytest
from qdrant_client import QdrantClient, models

from app.ingest.index import ensure_collection

DIM = 8
COMBOS = [("NVDA", 2026, "Q3"), ("NVDA", 2026, "Q2"), ("AAPL", 2026, "Q3"), ("AAPL", 2026, "Q2")]


@pytest.fixture(scope="module")
def client():
    c = QdrantClient(":memory:")
    ensure_collection(c, "t", DIM)
    rng = random.Random(0)
    pts = []
    for i in range(80):
        ticker, fy, fp = COMBOS[i % 4]
        pts.append(
            models.PointStruct(
                id=i,
                vector={
                    "dense": [rng.random() for _ in range(DIM)],
                    "bm25": models.SparseVector(indices=[1, 2 + i % 5], values=[1.0, 0.5]),
                },
                payload={
                    "ticker": ticker,
                    "fiscal_year": fy,
                    "fiscal_period": fp,
                    "section": "Item 1A" if i % 2 else "Item 2",
                },
            )
        )
    c.upsert("t", pts)
    return c


@pytest.mark.parametrize("ticker,fy,fp", COMBOS)
def test_filtered_hybrid_search_only_returns_matching_points(client, ticker, fy, fp):
    flt = models.Filter(
        must=[
            models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker)),
            models.FieldCondition(key="fiscal_year", match=models.MatchValue(value=fy)),
            models.FieldCondition(key="fiscal_period", match=models.MatchValue(value=fp)),
        ]
    )
    res = client.query_points(
        "t",
        prefetch=[
            models.Prefetch(query=[0.5] * DIM, using="dense", filter=flt, limit=40),
            models.Prefetch(
                query=models.SparseVector(indices=[1], values=[1.0]),
                using="bm25",
                filter=flt,
                limit=40,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=40,
        with_payload=True,
    )
    assert len(res.points) == 20
    assert {
        (p.payload["ticker"], p.payload["fiscal_year"], p.payload["fiscal_period"])
        for p in res.points
    } == {(ticker, fy, fp)}
