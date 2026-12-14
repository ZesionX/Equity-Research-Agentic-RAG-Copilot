"""M2 tools against the real stores and services (needs facts.db, Qdrant and .env keys).

pytest -m integration tests/integration/test_tools.py
"""

import time
from datetime import UTC, datetime, timedelta

import pytest

from app.core.config import get_settings
from app.core.db import connect
from app.memo.schema import QueryPlan
from app.tools.common import FiscalPeriod, latest_filed
from app.tools.news import et_date

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def conn():
    s = get_settings()
    if not s.FACTS_DB_PATH.exists():
        pytest.skip("facts.db not built; run scripts/ingest.py first")
    return connect(s.FACTS_DB_PATH, read_only=True)


def test_xbrl_nvda_and_jpm(conn):
    from app.tools.xbrl import get_facts

    evs = get_facts(QueryPlan(ticker="NVDA", metrics=["revenue_growth_yoy", "pe_ttm"]), None)
    assert {e.meta["roles"][0] for e in evs} >= {"current", "prior_year", "ttm"}
    assert all(e.kind == "xbrl_fact" and e.display and e.citation_url for e in evs)
    jpm = get_facts(QueryPlan(ticker="JPM", metrics=["revenue", "gross_margin"]), None)
    assert {e.meta["metric"] for e in jpm} == {
        "revenue",
        "net_interest_income",
        "noninterest_income",
    }


def test_filings_kb_nvda_risk(conn):
    from app.tools.filings_kb import search

    plan = QueryPlan(
        ticker="NVDA", intent="risk_review", kb_queries=["export controls", "supply constraints"]
    )
    period = FiscalPeriod(2027, "Q3")
    search(plan, period)  # load models
    t0 = time.perf_counter()
    evs = search(plan, period)
    elapsed = time.perf_counter() - t0
    assert elapsed < get_settings().TOOL_TIMEOUT_S, elapsed
    main = [e for e in evs if e.meta["role"] == "period"]
    extra = [e for e in evs if e.meta["role"] == "latest_10k_risk"]
    assert main and extra
    assert {(e.ticker, e.period) for e in main} == {("NVDA", "FY2027 Q3")}
    assert {(e.meta["form_type"], e.meta["section"]) for e in extra} == {("10-K", "Item 1A")}
    assert all(0 < len(e.text) <= 800 for e in evs)


def test_market_live_quote_time():
    from app.tools.market import get_snapshot

    now = datetime.now(UTC)
    evs = get_snapshot("NVDA", use_cache=False)
    price = next(e for e in evs if e.label == "Share price")
    assert price.value > 0
    # the provider's quote time: in the past, and recent (weekends / holidays allowed)
    assert now - timedelta(days=5) < price.as_of <= now + timedelta(minutes=1)
    cap = next(e for e in evs if e.label == "Market cap")
    assert cap.as_of == price.as_of and cap.value > 1e11


def test_news_after_latest_filing(conn):
    from app.tools.news import get_news

    since = latest_filed(conn, "NVDA")
    evs = get_news(QueryPlan(ticker="NVDA", intent="growth"), since)
    assert all(et_date(e.as_of) > since for e in evs)
    assert all(e.citation_url and e.text for e in evs)
