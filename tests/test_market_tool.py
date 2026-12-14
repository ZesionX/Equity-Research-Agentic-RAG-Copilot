"""market tool on recorded Finnhub / yfinance responses (tests/fixtures/tools, recorded by
scripts/record_tool_fixtures.py)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app.tools import market, providers
from app.tools.common import ToolError
from app.tools.providers import ProviderError

FIX = Path(__file__).parent / "fixtures" / "tools"


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


QUOTE, PROFILE = load("finnhub_quote_NVDA.json"), load("finnhub_profile_NVDA.json")
EARNINGS, YF = load("finnhub_earnings_NVDA.json"), load("yfinance_NVDA.json")
QUOTE_TIME = datetime.fromtimestamp(QUOTE["t"], UTC)
NOW = QUOTE_TIME + timedelta(minutes=3)


def _fail(*a, **k):
    raise ProviderError("boom")


@pytest.fixture
def calls(monkeypatch):
    """Recorded responses, with a call counter per provider function."""
    n = {"quote": 0, "profile": 0, "earnings": 0, "yf": 0}

    def rec(key, value):
        def fn(*a, **k):
            n[key] += 1
            return value

        return fn

    monkeypatch.setattr(providers, "finnhub_quote", rec("quote", QUOTE))
    monkeypatch.setattr(providers, "finnhub_profile", rec("profile", PROFILE))
    monkeypatch.setattr(providers, "finnhub_earnings", rec("earnings", EARNINGS))
    monkeypatch.setattr(providers, "yfinance_snapshot", rec("yf", YF))
    return n


@pytest.fixture
def db(tmp_path):
    return tmp_path / "audit.db"


def _by_label(evs):
    return {e.label: e for e in evs}


def test_finnhub_snapshot(calls, db):
    evs = market.get_snapshot("nvda", now=NOW, audit_db=db)
    by = _by_label(evs)
    price, cap, shares = by["Share price"], by["Market cap"], by["Shares outstanding"]
    assert price.value == QUOTE["c"] and price.unit == "USD/share"
    assert price.display == f"${QUOTE['c']:,.2f}"
    assert price.as_of == QUOTE_TIME  # the provider's quote time
    assert price.source_name == "Finnhub quote"
    assert price.meta["previous_close"] == QUOTE["pc"]
    # profile2 shares are in millions; market cap = live price x shares (not profile2's cap,
    # which is priced at the previous close)
    assert shares.value == PROFILE["shareOutstanding"] * 1_000_000
    assert shares.display.endswith("B shares")
    assert cap.value == pytest.approx(QUOTE["c"] * PROFILE["shareOutstanding"] * 1e6)
    assert cap.value != pytest.approx(PROFILE["marketCapitalization"] * 1e6)
    assert cap.as_of == QUOTE_TIME and cap.unit == "USD" and cap.display.endswith("T")
    assert cap.formula
    earn = by["Next earnings date"]
    assert earn.meta["date"] == EARNINGS[0]["date"] and earn.value is None
    assert EARNINGS[0]["date"] in earn.text
    assert all(e.kind == "market" and e.ticker == "NVDA" for e in evs)
    assert [e.id for e in evs] == [f"mkt-{i}" for i in range(1, len(evs) + 1)]
    assert calls["yf"] == 0


def test_cache_hit_keeps_provider_quote_time(calls, db):
    market.get_snapshot("NVDA", now=NOW, audit_db=db)
    calls_after_first = dict(calls)
    evs = market.get_snapshot("NVDA", now=NOW + timedelta(seconds=120), audit_db=db)
    assert calls == calls_after_first  # served from market_cache
    assert _by_label(evs)["Share price"].as_of == QUOTE_TIME  # not the cache-write time
    assert [e.id for e in evs][:2] == ["mkt-1", "mkt-2"]


def test_cache_expires_after_ttl(calls, db):
    market.get_snapshot("NVDA", now=NOW, audit_db=db)
    ttl = market.get_settings().MARKET_CACHE_TTL_S
    market.get_snapshot("NVDA", now=NOW + timedelta(seconds=ttl + 1), audit_db=db)
    assert calls["quote"] == 2


def test_quote_failure_falls_back_to_yfinance(calls, db, monkeypatch):
    monkeypatch.setattr(providers, "finnhub_quote", _fail)
    evs = market.get_snapshot("NVDA", now=NOW, audit_db=db)
    by = _by_label(evs)
    assert {e.source_name for e in evs} == {"yfinance (unofficial)"}
    assert by["Share price"].value == YF["price"]
    assert by["Share price"].as_of == datetime.fromisoformat(YF["quote_time"])
    assert by["Market cap"].value == pytest.approx(YF["price"] * YF["shares"])
    assert by["Next earnings date"].meta["date"] == YF["next_earnings"]


def test_profile_failure_falls_back_to_yfinance(calls, db, monkeypatch):
    monkeypatch.setattr(providers, "finnhub_profile", _fail)
    evs = market.get_snapshot("NVDA", now=NOW, audit_db=db)
    assert calls["yf"] == 1
    assert {e.source_name for e in evs} == {"yfinance (unofficial)"}


def test_earnings_failure_is_optional(calls, db, monkeypatch):
    monkeypatch.setattr(providers, "finnhub_earnings", _fail)
    evs = market.get_snapshot("NVDA", now=NOW, audit_db=db)
    assert "Next earnings date" not in _by_label(evs)
    assert _by_label(evs)["Share price"].source_name == "Finnhub quote"


def test_both_providers_fail_is_a_tool_error(calls, db, monkeypatch):
    monkeypatch.setattr(providers, "finnhub_quote", _fail)
    monkeypatch.setattr(providers, "yfinance_snapshot", _fail)
    with pytest.raises(ToolError, match="Finnhub failed.*yfinance failed"):
        market.get_snapshot("NVDA", now=NOW, audit_db=db)


def test_bank_ticker(monkeypatch, db):
    q, p = load("finnhub_quote_JPM.json"), load("finnhub_profile_JPM.json")
    monkeypatch.setattr(providers, "finnhub_quote", lambda t: q)
    monkeypatch.setattr(providers, "finnhub_profile", lambda t: p)
    monkeypatch.setattr(providers, "finnhub_earnings", lambda *a: load("finnhub_earnings_JPM.json"))
    by = _by_label(market.get_snapshot("JPM", now=NOW, audit_db=db, use_cache=False))
    assert by["Market cap"].value == pytest.approx(q["c"] * p["shareOutstanding"] * 1e6)
    assert by["Share price"].as_of == datetime.fromtimestamp(q["t"], UTC)
