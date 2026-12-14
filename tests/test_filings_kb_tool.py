"""filings_kb tool against qdrant-client's in-memory mode, with a deterministic fake embedder and
reranker (the real models are exercised in tests/integration/test_tools.py)."""

import hashlib
from datetime import date

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.db import init_facts_db
from app.ingest.facts import PeriodRow, write_periods
from app.ingest.index import ensure_collection
from app.memo.schema import QueryPlan
from app.tools.common import FiscalPeriod
from app.tools.filings_kb import best_window, latest_10k_for, search

DIM = 16
COLL = "kb_test"


def _vec(text: str) -> np.ndarray:
    v = np.zeros(DIM)
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v / (np.linalg.norm(v) or 1.0)


class _Sparse:
    def __init__(self, text):
        ids = sorted({int(hashlib.md5(w.encode()).hexdigest(), 16) % 1000 for w in text.split()})
        self.indices, self.values = np.array(ids), np.ones(len(ids))


class _Model:
    def __init__(self, kind):
        self.kind = kind

    def query_embed(self, q):
        yield _vec(q) if self.kind == "dense" else _Sparse(q.lower())


class FakeEmbedder:
    dense, sparse = _Model("dense"), _Model("sparse")


class FakeRanker:
    """Score = query words found in the passage (ties keep input order)."""

    def rerank(self, req):
        words = set(req.query.lower().split())
        scored = [
            {**p, "score": float(sum(w in p["text"].lower() for w in words))} for p in req.passages
        ]
        return sorted(scored, key=lambda p: -p["score"])


# (ticker, form, fy, fp, section, accession, text)
DOCS = [
    ("NVDA", "10-Q", 2026, "Q3", "Item 1A", "Q3", "export controls restrict data center sales"),
    ("NVDA", "10-Q", 2026, "Q3", "Item 1A", "Q3", "see risk factors in our annual report"),
    ("NVDA", "10-Q", 2026, "Q3", "Item 2", "Q3", "data center revenue grew on blackwell demand"),
    ("NVDA", "10-Q", 2026, "Q2", "Item 2", "Q2", "export controls data center revenue declined"),
    ("NVDA", "10-K", 2025, "FY", "Item 1A", "K25", "export controls and supply chain risk"),
    ("NVDA", "10-K", 2025, "FY", "Item 1A", "K25", "competition in data center accelerators"),
    ("NVDA", "10-K", 2025, "FY", "Item 7", "K25", "export controls md&a discussion"),
    ("NVDA", "10-K", 2024, "FY", "Item 1A", "K24", "older export controls risk factor"),
    ("NVDA", "8-K", 2026, "Q3", "EX-99.1", "8K", "record data center revenue export controls"),
    ("AAPL", "10-Q", 2026, "Q3", "Item 1A", "AQ3", "export controls data center risk"),
]


@pytest.fixture(scope="module")
def client():
    c = QdrantClient(":memory:")
    ensure_collection(c, COLL, DIM)
    pts = []
    for i, (t, form, fy, fp, sec, acc, text) in enumerate(DOCS):
        sp = _Sparse(text)
        pts.append(
            models.PointStruct(
                id=i,
                vector={
                    "dense": _vec(text).tolist(),
                    "bm25": models.SparseVector(
                        indices=sp.indices.tolist(), values=sp.values.tolist()
                    ),
                },
                payload={
                    "ticker": t,
                    "form_type": form,
                    "fiscal_year": fy,
                    "fiscal_period": fp,
                    "section": sec,
                    "section_title": "Risk Factors" if sec == "Item 1A" else "Other",
                    "filed_date": "2025-11-19" if fy == 2026 else "2025-02-26",
                    "accession_no": f"{t}-{acc}",
                    "source_url": f"https://sec/{t}/{acc}",
                    "chunk_index": i,
                    "text": f"[{t} | {form} | FY{fy} {fp} | {sec}] {text}",
                },
            )
        )
    c.upsert(COLL, pts)
    return c


@pytest.fixture
def conn():
    c = init_facts_db(":memory:")

    def row(acc, form, fy, fp, end):
        return PeriodRow(
            f"NVDA-{acc}", "NVDA", "0001045810", form, fy, fp, end, end, f"https://sec/{acc}"
        )

    write_periods(
        c,
        [
            row("K24", "10-K", 2024, "FY", date(2024, 1, 28)),
            row("K25", "10-K", 2025, "FY", date(2025, 1, 26)),
            row("Q2", "10-Q", 2026, "Q2", date(2025, 7, 27)),
            row("Q3", "10-Q", 2026, "Q3", date(2025, 10, 26)),
        ],
    )
    return c


@pytest.fixture
def run(client, conn):
    s = Settings(QDRANT_COLLECTION=COLL, PREFETCH_K=40, RERANK_K=6)

    def _run(plan, period):
        return search(
            plan, period, client=client, embedder=FakeEmbedder(), ranker=FakeRanker(),
            conn=conn, settings=s,
        )  # fmt: skip

    return _run


def _plan(**kw):
    return QueryPlan(ticker="NVDA", tools=["filings_kb"], **kw)


def test_filter_keeps_ticker_and_period(run):
    evs = run(_plan(kb_queries=["export controls data center"]), FiscalPeriod(2026, "Q3"))
    assert evs
    assert {(e.ticker, e.meta["fiscal_year"], e.meta["fiscal_period"]) for e in evs} == {
        ("NVDA", 2026, "Q3")
    }
    assert [e.id for e in evs] == [f"kb-{i}" for i in range(1, len(evs) + 1)]
    top = evs[0]
    assert top.kind == "filing_chunk"
    assert top.meta["rerank_score"] >= evs[-1].meta["rerank_score"]
    assert not top.text.startswith("[")  # context header stripped; the label carries it


def test_sections_filter(run):
    evs = run(
        _plan(kb_queries=["export controls"], kb_sections=["Item 2"]), FiscalPeriod(2026, "Q3")
    )
    assert {e.meta["section"] for e in evs} == {"Item 2"}


def test_risk_intent_adds_item_1a_of_latest_10k(run):
    evs = run(
        _plan(intent="risk_review", kb_queries=["export controls risk"]), FiscalPeriod(2026, "Q3")
    )
    extra = [e for e in evs if e.meta["role"] == "latest_10k_risk"]
    assert extra and {e.meta["accession_no"] for e in extra} == {"NVDA-K25"}  # not K24
    assert {e.meta["section"] for e in extra} == {"Item 1A"}
    assert extra[0].label == "NVDA 10-K FY2025, Item 1A"
    assert extra[0].source_name == "SEC 10-K"
    assert extra[0].citation_url == "https://sec/NVDA/K25"
    assert extra[0].as_of.isoformat() == "2025-02-26T00:00:00+00:00"
    ids = [e.meta["point_id"] for e in evs]
    assert len(ids) == len(set(ids))


def test_non_risk_intent_does_not_add_10k(run):
    evs = run(_plan(intent="growth", kb_queries=["export controls"]), FiscalPeriod(2026, "Q3"))
    assert all(e.meta["role"] == "period" for e in evs)


def test_q4_searches_the_fy_label(run):
    evs = run(_plan(kb_queries=["export controls"]), FiscalPeriod(2025, "Q4"))
    assert evs and {e.meta["fiscal_period"] for e in evs} == {"FY"}


def test_no_period_searches_all_periods_of_the_ticker(run):
    evs = run(_plan(kb_queries=["export controls"]), None)
    assert {e.ticker for e in evs} == {"NVDA"}
    assert len({e.meta["fiscal_year"] for e in evs}) > 1


def test_default_query_when_plan_has_none(run):
    evs = run(_plan(intent="risk_review"), FiscalPeriod(2026, "Q3"))
    assert evs and evs[0].meta["query"] == "principal risk factors"


def test_latest_10k_for_period(conn):
    assert latest_10k_for(conn, "NVDA", FiscalPeriod(2026, "Q3")) == "NVDA-K25"
    assert latest_10k_for(conn, "NVDA", FiscalPeriod(2025, "FY")) == "NVDA-K25"
    assert latest_10k_for(conn, "NVDA", FiscalPeriod(2025, "Q2")) == "NVDA-K24"
    assert latest_10k_for(conn, "NVDA", None) == "NVDA-K25"


def test_best_window_prefers_query_terms_and_respects_limit():
    filler = "Our business depends on many factors described elsewhere in this report. " * 12
    key = "New export controls on data center products could reduce revenue materially. "
    text = "[NVDA | 10-Q | FY2026 Q3 | Item 1A] " + filler + key + filler
    out = best_window(text, "export controls data center", limit=300)
    assert len(out) <= 300 and "export controls" in out
    assert best_window("short text", "x") == "short text"


def test_rerank_in_small_batches_keeps_best_first():
    from app.tools import filings_kb

    class Recording(FakeRanker):
        sizes: list[int] = []

        def rerank(self, req):
            self.sizes.append(len(req.passages))
            return super().rerank(req)

    texts = ["export", "nothing", "export controls", "controls", "export controls risk"]
    points = [
        models.ScoredPoint(id=i, version=0, score=0.0, payload={"text": t})
        for i, t in enumerate(texts)
    ]
    ranker = Recording()
    out = filings_kb._rerank(ranker, "export controls risk", points, batch=2)
    assert ranker.sizes == [2, 2, 1]
    assert [p.payload["text"] for p, _ in out][:2] == ["export controls risk", "export controls"]
    assert [s for _, s in out] == sorted((s for _, s in out), reverse=True)


def test_rerank_off_keeps_fusion_order_and_needs_no_ranker(client, conn):
    class NoRanker:
        def rerank(self, req):
            raise AssertionError("the ranker must not be called with RERANK off")

    s = Settings(QDRANT_COLLECTION=COLL, PREFETCH_K=40, RERANK_K=6, RERANK=False)
    evs = search(
        _plan(intent="risk_review", kb_queries=["export controls risk"]), FiscalPeriod(2026, "Q3"),
        client=client, embedder=FakeEmbedder(), ranker=NoRanker(), conn=conn, settings=s,
    )  # fmt: skip
    assert evs and {e.ticker for e in evs} == {"NVDA"}
    main = [e.meta["rerank_score"] for e in evs if e.meta["role"] == "period"]
    assert main == sorted(main, reverse=True)
    assert any(e.meta["role"] == "latest_10k_risk" for e in evs)
