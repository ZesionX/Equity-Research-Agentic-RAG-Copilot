"""filings_kb tool (SPEC.md, "Tool contracts" / `filings_kb`): narrative chunks as evidence.

For each of up to 3 `kb_queries`: dense + BM25 prefetch inside a Qdrant filter (ticker, fiscal
period, sections), reciprocal rank fusion, then FlashRank rerank of the top RERANK_CANDIDATES
fused hits with that query. For risk intents, Item 1A of the latest 10-K is searched as well,
because 10-Q risk sections often only point back to it. Chunks are narrative text only: never a
source of figures (hard rule 2).
"""

from __future__ import annotations

import logging
import re
import sqlite3
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient, models

from app.core.config import Settings, get_settings
from app.core.db import connect
from app.ingest.index import Embedder, get_client, qdrant_retry
from app.memo.schema import Evidence, QueryPlan
from app.tools.common import (
    TEXT_MAX_CHARS,
    FiscalPeriod,
    ToolError,
    as_fiscal_period,
    day_start_utc,
    number_ids,
)

log = logging.getLogger(__name__)

RISK_INTENTS = {"risk_review", "valuation_vs_risk"}
MAX_QUERIES = 3
MAX_MAIN = 12  # 2 x RERANK_K across all queries: bounds the writer's input (DECISIONS.md M2)
MAX_RISK_10K = 3  # extra chunks from the latest 10-K's Item 1A
DEFAULT_QUERIES = {  # when the planner gave no kb_queries
    "valuation_vs_risk": "key risks to the business and the outlook",
    "risk_review": "principal risk factors",
    "growth": "revenue growth drivers by segment and product",
    "profitability": "gross margin and operating expense drivers",
    "catalysts": "outlook, product launches and upcoming events",
    "general": "business overview and recent results",
}
_HEADER = re.compile(r"^\[[^\]]*\]\s*")
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the and for with that this from what are was were has have how its into our their about "
    "does did which risk risks".split()
)


# --------------------------------------------------------------------------- models
@lru_cache
def _embedder() -> Embedder:
    return Embedder()


@lru_cache
def _ranker() -> Any:
    from flashrank import Ranker

    s = get_settings()
    return Ranker(model_name=s.RERANK_MODEL, cache_dir=str(s.CACHE_DIR / "models"))


@lru_cache
def _client() -> QdrantClient:
    return get_client()


# --------------------------------------------------------------------------- filters
def _match(key: str, value: Any) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def period_filter(ticker: str, p: FiscalPeriod | None, sections: list[str]) -> models.Filter:
    """Ticker always; fiscal label when a period is resolved (Q4 lives in the 10-K / its 8-K,
    labelled FY); section codes when the plan names any."""
    must = [_match("ticker", ticker)]
    if p is not None:
        fp = "FY" if p.fiscal_period == "Q4" else p.fiscal_period
        must += [_match("fiscal_year", p.fiscal_year), _match("fiscal_period", fp)]
    if sections:
        must.append(models.FieldCondition(key="section", match=models.MatchAny(any=sections)))
    return models.Filter(must=must)


def risk_10k_filter(ticker: str, accession_no: str) -> models.Filter:
    return models.Filter(
        must=[
            _match("ticker", ticker),
            _match("accession_no", accession_no),
            _match("section", "Item 1A"),
        ]
    )


def latest_10k_for(conn: sqlite3.Connection, ticker: str, p: FiscalPeriod | None) -> str | None:
    """Accession of the latest 10-K at the requested period (the one a 10-Q refers back to);
    the latest overall when no period is resolved."""
    sql = "SELECT accession_no FROM periods WHERE ticker=? AND form='10-K'"
    args: list[Any] = [ticker]
    if p is not None:
        last_fy = p.fiscal_year if p.fiscal_period in ("FY", "Q4") else p.fiscal_year - 1
        sql += " AND fiscal_year <= ?"
        args.append(last_fy)
    row = conn.execute(sql + " ORDER BY period_end DESC LIMIT 1", args).fetchone()
    return row[0] if row else None


# --------------------------------------------------------------------------- retrieval
@qdrant_retry
def _hybrid(
    client: QdrantClient, s: Settings, emb: Any, query: str, flt: models.Filter
) -> list[models.ScoredPoint]:
    dense = next(iter(emb.dense.query_embed(query))).tolist()
    sp = next(iter(emb.sparse.query_embed(query)))
    res = client.query_points(
        collection_name=s.QDRANT_COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using="dense", filter=flt, limit=s.PREFETCH_K),
            models.Prefetch(
                query=models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist()),
                using="bm25",
                filter=flt,
                limit=s.PREFETCH_K,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=s.PREFETCH_K,
        with_payload=True,
    )
    return list(res.points)


def _rerank(
    ranker: Any, query: str, points: list[models.ScoredPoint], batch: int = 1
) -> list[tuple[Any, float]]:
    """FlashRank scores for (point, score), best first."""
    if not points:
        return []
    from flashrank import RerankRequest

    by_id = {str(p.id): p for p in points}
    passages = [{"id": pid, "text": p.payload.get("text", "")} for pid, p in by_id.items()]
    # Small batches: one batch of 20 x 512 tokens took peak RSS from ~360 to ~800 MB, past
    # Render's 512 MB; one at a time peaks at ~400 MB and is no slower on CPU. The
    # cross-encoder scores each (query, passage) pair alone, so batching does not change them.
    step = max(1, batch)
    ranked = []
    for i in range(0, len(passages), step):
        ranked += ranker.rerank(RerankRequest(query=query, passages=passages[i : i + step]))
    ranked.sort(key=lambda r: float(r["score"]), reverse=True)
    return [(by_id[str(r["id"])], float(r["score"])) for r in ranked]


def _search(
    client, s, emb, ranker, queries: list[str], flt: models.Filter, keep_per_query: int
) -> dict[str, tuple[Any, float, str]]:
    """Best score per point across queries: point id -> (point, score, query). The score is
    FlashRank's, or with RERANK off (the 0.1-CPU hosted demo) the hybrid RRF fusion score."""
    best: dict[str, tuple[Any, float, str]] = {}
    for q in queries:
        fused = _hybrid(client, s, emb, q, flt)[: s.RERANK_CANDIDATES]
        if s.RERANK:
            scored = _rerank(ranker, q, fused, s.RERANK_BATCH)
        else:
            scored = [(p, float(p.score)) for p in fused]  # already in fusion order
        for point, score in scored[:keep_per_query]:
            pid = str(point.id)
            if pid not in best or score > best[pid][1]:
                best[pid] = (point, score, q)
    return best


# --------------------------------------------------------------------------- text
def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}


def best_window(text: str, query: str, limit: int = TEXT_MAX_CHARS) -> str:
    """The run of whole sentences (at most `limit` chars) sharing most terms with the query;
    the earliest such run wins ties. Long sentences are cut at a word boundary."""
    text = " ".join(_HEADER.sub("", text).split())
    if len(text) <= limit:
        return text
    sents = [x for x in _SENTENCE.split(text) if x]
    q = _terms(query)
    best, best_score = "", -1
    for i in range(len(sents)):
        window = sents[i]
        j = i + 1
        while j < len(sents) and len(window) + 1 + len(sents[j]) <= limit:
            window = f"{window} {sents[j]}"
            j += 1
        score = len(q & _terms(window))
        if score > best_score:
            best, best_score = window, score
    if len(best) > limit:
        cut = best[: limit - 1]
        best = cut[: cut.rfind(" ")] if " " in cut else cut
        best = best.rstrip(" ,;:") + "…"
    return best


def _label(pl: dict) -> str:
    fy, fp = pl.get("fiscal_year"), pl.get("fiscal_period")
    period = FiscalPeriod(fy, fp).label if fy and fp else ""
    return f"{pl['ticker']} {pl['form_type']} {period}, {pl['section']}".replace("  ", " ")


def _evidence(point: Any, score: float, query: str, role: str) -> Evidence:
    pl = point.payload
    fy, fp = pl.get("fiscal_year"), pl.get("fiscal_period")
    return Evidence(
        id="",
        kind="filing_chunk",
        ticker=pl["ticker"],
        label=_label(pl),
        period=FiscalPeriod(fy, fp).label if fy and fp else None,
        as_of=day_start_utc(pl["filed_date"]),
        source_name=f"SEC {pl['form_type']}",
        citation_url=pl.get("source_url"),
        text=best_window(pl.get("text", ""), query),
        meta={
            "accession_no": pl.get("accession_no"),
            "form_type": pl.get("form_type"),
            "section": pl.get("section"),
            "section_title": pl.get("section_title"),
            "fiscal_year": fy,
            "fiscal_period": fp,
            "filed_date": pl.get("filed_date"),
            "chunk_index": pl.get("chunk_index"),
            "point_id": str(point.id),
            "rerank_score": round(score, 6),
            "query": query,
            "role": role,
        },
    )


def search(
    plan: QueryPlan,
    period: object | None,
    *,
    client: QdrantClient | None = None,
    embedder: Any = None,
    ranker: Any = None,
    conn: sqlite3.Connection | None = None,
    settings: Settings | None = None,
) -> list[Evidence]:
    """Filtered hybrid search + rerank for the plan's queries at `period` (None: no period
    filter). Returns `filing_chunk` evidence, best first, with temporary IDs kb-1.."""
    if not plan.ticker:
        raise ToolError("filings_kb: plan has no ticker")
    s = settings or get_settings()
    client = client or _client()
    emb = embedder or _embedder()
    ranker = ranker or (_ranker() if s.RERANK else None)
    ticker = plan.ticker.upper()
    p = as_fiscal_period(period)
    queries = [q for q in plan.kb_queries if q.strip()][:MAX_QUERIES] or [
        DEFAULT_QUERIES.get(plan.intent, DEFAULT_QUERIES["general"])
    ]

    flt = period_filter(ticker, p, list(plan.kb_sections))
    main = _search(client, s, emb, ranker, queries, flt, s.RERANK_K)
    picked = sorted(main.values(), key=lambda t: -t[1])[:MAX_MAIN]
    out = [_evidence(pt, sc, q, "period") for pt, sc, q in picked]

    if plan.intent in RISK_INTENTS:
        own = conn is None
        if own:
            conn = connect(s.FACTS_DB_PATH, read_only=True)
        try:
            acc = latest_10k_for(conn, ticker, p)
        finally:
            if own:
                conn.close()
        if acc is None:
            log.info("filings_kb: no 10-K in window for %s at %s", ticker, p)
        else:
            # first query only: each rerank pass costs ~1.4 s on CPU (DECISIONS.md M2)
            risk = _search(
                client, s, emb, ranker, queries[:1], risk_10k_filter(ticker, acc), MAX_RISK_10K
            )
            extra = [v for k, v in risk.items() if k not in main]
            for pt, sc, q in sorted(extra, key=lambda t: -t[1])[:MAX_RISK_10K]:
                out.append(_evidence(pt, sc, q, "latest_10k_risk"))

    for ev, tmp in zip(out, number_ids("kb", len(out)), strict=True):
        ev.id = tmp
    return out
