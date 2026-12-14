"""news tool (SPEC.md, "Tool contracts" / `news`): what happened after the latest filing.

`since` is the filed date of the latest 10-K/10-Q (`common.latest_filed`). News dated on or
before it is already reflected in that filing, so it is dropped, as is anything undated.
Dates are compared as US Eastern calendar dates, the calendar of SEC filing dates.

Finnhub company news from `since` to today, de-duplicated by normalised headline. Items are
ranked by whether they name the company (headline, then summary, then neither), newest first
within each tier, and the first NEWS_MAX_ITEMS are kept. Tavily adds at most one search, only
for `catalysts` / `valuation_vs_risk` with a `news_query`.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, date, datetime, time
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from app.core.config import get_settings, load_company_names
from app.memo.schema import Evidence, QueryPlan
from app.tools import providers
from app.tools.common import ToolError, number_ids, truncate
from app.tools.providers import ProviderError

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
TAVILY_INTENTS = {"catalysts", "valuation_vs_risk"}
TAVILY_MAX_RESULTS = 5
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _norm(headline: str) -> str:
    return _NON_ALNUM.sub(" ", headline.lower()).strip()


def et_date(ts: datetime) -> date:
    """US Eastern calendar date of a timestamp. A bare date (00:00:00 UTC exactly, as some
    sources publish) keeps its own date rather than shifting to the previous ET day."""
    ts = ts if ts.tzinfo else ts.replace(tzinfo=UTC)
    if ts.astimezone(UTC).time() == time(0, 0):
        return ts.astimezone(UTC).date()
    return ts.astimezone(ET).date()


def mention_tier(ticker: str, names: list[str], headline: str, summary: str) -> int:
    """0: company named in the headline, 1: in the summary, 2: neither."""
    pats = [re.compile(rf"\b{re.escape(ticker)}\b")]  # ticker: case-sensitive (COST != cost)
    pats += [re.compile(rf"\b{re.escape(n)}\b", re.IGNORECASE) for n in names]
    if any(p.search(headline) for p in pats):
        return 0
    if any(p.search(summary) for p in pats):
        return 1
    return 2


def _finnhub_items(ticker: str, since: date, today: date) -> list[dict]:
    out = []
    for n in providers.finnhub_company_news(ticker, since, today):
        if not n.get("datetime") or not (n.get("headline") or "").strip():
            continue
        out.append(
            {
                "published": datetime.fromtimestamp(n["datetime"], UTC),
                "headline": n["headline"].strip(),
                "summary": (n.get("summary") or "").strip(),
                "url": n.get("url"),
                "source_name": f"{n.get('source') or 'Unknown'} via Finnhub",
                "meta": {"provider": "finnhub", "finnhub_id": n.get("id")},
            }
        )
    return out


def _tavily_items(query: str, since: date) -> list[dict]:
    out = []
    for r in providers.tavily_news(query, since, TAVILY_MAX_RESULTS):
        raw = r.get("published_date")
        if not raw or not (r.get("title") or "").strip():
            continue
        try:
            published = parsedate_to_datetime(raw)  # RFC 1123 (M0 smoke test)
        except (TypeError, ValueError):
            log.info("news: unparseable Tavily date %r", raw)
            continue
        domain = urlparse(r.get("url") or "").netloc.removeprefix("www.") or "web"
        out.append(
            {
                "published": published.astimezone(UTC),
                "headline": r["title"].strip(),
                "summary": (r.get("content") or "").strip(),
                "url": r.get("url"),
                "source_name": f"{domain} via Tavily",
                "meta": {"provider": "tavily", "tavily_score": r.get("score")},
            }
        )
    return out


def _evidence(ticker: str, item: dict, tier: int) -> Evidence:
    headline, summary = item["headline"], item["summary"]
    text = headline if not summary else f"{headline}. {summary}"
    return Evidence(
        id="",
        kind="news",
        ticker=ticker,
        label=truncate(headline, 160),
        as_of=item["published"],
        source_name=item["source_name"],
        citation_url=item["url"],
        text=truncate(text),
        meta={
            **item["meta"],
            "mention_tier": tier,
            "published_et": et_date(item["published"]).isoformat(),
        },
    )


def get_news(plan: QueryPlan, since: date, *, today: date | None = None) -> list[Evidence]:
    """News about `plan.ticker` published after `since` (US Eastern dates). Raises ToolError
    only when every source that was tried failed."""
    if not plan.ticker:
        raise ToolError("news: plan has no ticker")
    ticker = plan.ticker.upper()
    names = load_company_names().get(ticker, [])
    today = today or datetime.now(ET).date()
    limit = get_settings().NEWS_MAX_ITEMS

    errors: list[str] = []
    try:
        finnhub = _finnhub_items(ticker, since, today)
    except ProviderError as e:
        errors.append(str(e))
        finnhub = []

    tavily: list[dict] = []
    tried_tavily = plan.intent in TAVILY_INTENTS and bool(plan.news_query)
    if tried_tavily:
        try:
            tavily = _tavily_items(plan.news_query, since)
        except ProviderError as e:
            errors.append(str(e))
    if errors and len(errors) == 1 + tried_tavily:
        raise ToolError("news: " + "; ".join(errors))
    for e in errors:
        log.warning("news: %s", e)

    def ranked(items: list[dict], seen: set[str]) -> list[tuple[int, dict]]:
        fresh = [i for i in items if et_date(i["published"]) > since]
        fresh.sort(key=lambda i: i["published"], reverse=True)
        out = []
        for i in fresh:
            key = _norm(i["headline"])
            if key in seen or (i["url"] and i["url"] in seen):
                continue
            seen.update({key, i["url"]} - {None})
            out.append((mention_tier(ticker, names, i["headline"], i["summary"]), i))
        return sorted(out, key=lambda t: t[0])  # stable: newest first within a tier

    seen: set[str] = set()
    kept = ranked(finnhub, seen)[:limit] + ranked(tavily, seen)
    evs = [_evidence(ticker, item, tier) for tier, item in kept]
    for ev, tmp in zip(evs, number_ids("news", len(evs)), strict=True):
        ev.id = tmp
    return evs
