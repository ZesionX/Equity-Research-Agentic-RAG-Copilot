"""news tool on recorded Finnhub / Tavily responses. The cut-off is NVDA's real latest filing
date at recording time (tests/fixtures/tools/_recording.json)."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from app.memo.schema import QueryPlan
from app.tools import news, providers
from app.tools.common import ToolError
from app.tools.news import et_date, get_news, mention_tier
from app.tools.providers import ProviderError

FIX = Path(__file__).parent / "fixtures" / "tools"


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


SINCE = date.fromisoformat(load("_recording.json")["nvda_latest_filed"])
TODAY = date(2026, 12, 10)
FINNHUB, TAVILY = load("finnhub_news_NVDA.json"), load("tavily_news_NVDA.json")


def _fail(*a, **k):
    raise ProviderError("boom")


@pytest.fixture
def recorded(monkeypatch):
    calls = {"tavily": 0}

    def tav(*a, **k):
        calls["tavily"] += 1
        return TAVILY

    monkeypatch.setattr(providers, "finnhub_company_news", lambda *a, **k: list(FINNHUB))
    monkeypatch.setattr(providers, "tavily_news", tav)
    return calls


def _plan(**kw):
    return QueryPlan(ticker="NVDA", tools=["news"], **kw)


def test_nothing_dated_on_or_before_the_latest_filing(recorded):
    evs = get_news(_plan(intent="catalysts", news_query="NVIDIA outlook"), SINCE, today=TODAY)
    assert evs
    assert all(et_date(e.as_of) > SINCE for e in evs)
    assert all(e.meta["published_et"] > SINCE.isoformat() for e in evs)
    # the fixture really does hold items on/before the cut-off, which were dropped
    assert any(et_date(datetime.fromtimestamp(n["datetime"], UTC)) <= SINCE for n in FINNHUB)


def test_finnhub_items_shape_limit_and_order(recorded):
    evs = get_news(_plan(intent="growth"), SINCE, today=TODAY)
    assert 0 < len(evs) <= news.get_settings().NEWS_MAX_ITEMS
    assert recorded["tavily"] == 0  # Tavily only for catalysts / valuation_vs_risk
    e = evs[0]
    assert e.kind == "news" and e.ticker == "NVDA" and e.id == "news-1"
    assert e.source_name.endswith(" via Finnhub")
    assert e.citation_url and e.text.startswith(e.label.rstrip("…")[:40])
    assert len(e.text) <= 800
    tiers = [x.meta["mention_tier"] for x in evs]
    assert tiers == sorted(tiers)  # company-named items first
    assert tiers[0] == 0
    for tier in set(tiers):  # newest first within a tier
        times = [x.as_of for x in evs if x.meta["mention_tier"] == tier]
        assert times == sorted(times, reverse=True)


def test_tavily_filters_undated_and_old_items(recorded):
    evs = get_news(_plan(intent="catalysts", news_query="NVIDIA outlook"), SINCE, today=TODAY)
    assert recorded["tavily"] == 1
    tav = [e for e in evs if e.meta["provider"] == "tavily"]
    assert any(r.get("published_date") is None for r in TAVILY)  # undated page was dropped
    assert all(e.citation_url for e in tav)
    # date-only stamps (00:00:00 GMT) keep their own date: 10 Dec stays, 9 Dec 13:03 GMT goes
    kept_titles = {e.label for e in tav}
    for r in TAVILY:
        d = r.get("published_date")
        if d == "Thu, 10 Dec 2026 00:00:00 GMT":
            assert any(r["title"].strip()[:40] in t for t in kept_titles)
        if d and ("09 Dec 2026" in d or "08 Dec 2026" in d):
            assert not any(r["title"].strip()[:40] in t for t in kept_titles)


def test_tavily_skipped_without_news_query(recorded):
    get_news(_plan(intent="catalysts"), SINCE, today=TODAY)
    assert recorded["tavily"] == 0


def test_duplicate_headlines_are_dropped(monkeypatch):
    base = {"category": "company", "related": "NVDA", "source": "X", "summary": "s", "image": ""}
    items = [
        {**base, "id": 1, "datetime": 1796925000, "headline": "Nvidia beats, raises guide!",
         "url": "https://a/1"},
        {**base, "id": 2, "datetime": 1796924000, "headline": "NVIDIA beats raises guide",
         "url": "https://b/2"},
        {**base, "id": 3, "datetime": 1796923000, "headline": "Other Nvidia story",
         "url": "https://a/1"},
    ]  # fmt: skip
    monkeypatch.setattr(providers, "finnhub_company_news", lambda *a, **k: items)
    evs = get_news(_plan(), SINCE, today=TODAY)
    assert [e.meta["finnhub_id"] for e in evs] == [1]  # newest copy wins; same URL also dropped


def test_finnhub_failure_without_tavily_is_a_tool_error(monkeypatch):
    monkeypatch.setattr(providers, "finnhub_company_news", _fail)
    with pytest.raises(ToolError, match="boom"):
        get_news(_plan(intent="growth"), SINCE, today=TODAY)


def test_finnhub_failure_with_tavily_returns_tavily(recorded, monkeypatch):
    monkeypatch.setattr(providers, "finnhub_company_news", _fail)
    evs = get_news(_plan(intent="catalysts", news_query="NVIDIA outlook"), SINCE, today=TODAY)
    assert evs and {e.meta["provider"] for e in evs} == {"tavily"}


def test_both_fail_is_a_tool_error(monkeypatch):
    monkeypatch.setattr(providers, "finnhub_company_news", _fail)
    monkeypatch.setattr(providers, "tavily_news", _fail)
    with pytest.raises(ToolError):
        get_news(_plan(intent="catalysts", news_query="q"), SINCE, today=TODAY)


@pytest.mark.parametrize(
    "ts,expected",
    [
        (datetime(2026, 12, 10, 3, 0, tzinfo=UTC), date(2026, 12, 9)),  # 22:00 ET on the 9th
        (datetime(2026, 12, 10, 15, 0, tzinfo=UTC), date(2026, 12, 10)),
        (datetime(2026, 12, 10, 0, 0, tzinfo=UTC), date(2026, 12, 10)),  # bare date
    ],
)
def test_et_date(ts, expected):
    assert et_date(ts) == expected


def test_mention_tier():
    assert mention_tier("COST", ["Costco"], "Costco sales rise", "") == 0
    assert mention_tier("COST", ["Costco"], "Input cost pressures", "costs up") == 2
    assert mention_tier("COST", ["Costco"], "Retail roundup", "COST shares rose") == 1
    assert mention_tier("META", ["Meta"], "Metal prices fall", "") == 2
    assert mention_tier("META", ["Meta"], "meta unveils glasses", "") == 0
