"""market tool (SPEC.md, "Tool contracts" / `market`): live price, market cap, next earnings.

Finnhub first (`/quote`, `/stock/profile2`, `/calendar/earnings`); if the quote or the share
count fails, yfinance for everything, with source_name "yfinance (unofficial)". The snapshot
is cached in audit.db `market_cache` for MARKET_CACHE_TTL_S.

`as_of` is always the provider's quote time (Finnhub `t`, yfinance's last 1-minute bar), never
the time the cache was written. Finnhub's profile2 market cap is priced at the previous close,
so market cap is computed as the live price x shares outstanding (Finnhub reports shares in
millions; converted to shares first).
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from app.analytics import mathlib
from app.analytics.fmt import fmt
from app.core.config import get_settings
from app.core.db import init_audit_db
from app.memo.schema import Evidence
from app.tools import providers
from app.tools.common import ToolError, number_ids
from app.tools.providers import ProviderError

log = logging.getLogger(__name__)

EARNINGS_LOOKAHEAD_DAYS = 120
YF_SOURCE = "yfinance (unofficial)"
_HOURS = {"amc": "after market close", "bmo": "before market open", "dmh": "during market hours"}


def _cache_key(ticker: str) -> str:
    return f"snapshot:{ticker}"


def _read_cache(db: Path, ticker: str, now: datetime, ttl_s: int) -> list[Evidence] | None:
    conn = init_audit_db(db)
    try:
        row = conn.execute(
            "SELECT payload, as_of FROM market_cache WHERE key = ?", (_cache_key(ticker),)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    written = datetime.fromisoformat(row["as_of"])
    if (now - written).total_seconds() > ttl_s:
        return None
    return [Evidence.model_validate(d) for d in json.loads(row["payload"])]


def _write_cache(db: Path, ticker: str, evs: list[Evidence], now: datetime) -> None:
    # market_cache.as_of is the cache-write time (TTL bookkeeping); evidence keeps its own
    # provider as_of inside the payload.
    payload = json.dumps([e.model_dump(mode="json") for e in evs])
    conn = init_audit_db(db)
    try:
        conn.execute(
            "INSERT INTO market_cache (key, payload, as_of) VALUES (?, ?, ?) "
            "ON CONFLICT (key) DO UPDATE SET payload = excluded.payload, as_of = excluded.as_of",
            (_cache_key(ticker), payload, now.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def _ev(ticker: str, **kw) -> Evidence:
    return Evidence(id="", kind="market", ticker=ticker, **kw)


def _price_and_cap(
    ticker: str, price: float, shares: float, quote_time: datetime, source: str, meta: dict
) -> list[Evidence]:
    cap = mathlib.market_cap(price, shares)
    return [
        _ev(
            ticker,
            label="Share price",
            value=price,
            unit="USD/share",
            display=fmt(price, "USD/share"),
            as_of=quote_time,
            source_name=source,
            meta=meta,
        ),
        _ev(
            ticker,
            label="Market cap",
            value=cap,
            unit="USD",
            display=fmt(cap, "USD"),
            as_of=quote_time,
            source_name=source,
            formula="share price x shares outstanding",
            meta={"price": price, "shares_outstanding": shares},
        ),
    ]


def _shares(ticker: str, shares: float, fetched: datetime, source: str) -> Evidence:
    return _ev(
        ticker,
        label="Shares outstanding",
        value=shares,
        unit="shares",
        display=fmt(shares, "shares"),
        as_of=fetched,
        source_name=source,
        meta={"as_of_source": "fetch time (the provider gives no date for this figure)"},
    )


def _earnings(
    ticker: str, day: str, hour: str | None, fetched: datetime, source: str, meta: dict
) -> Evidence:
    when = f" ({_HOURS[hour]})" if hour in _HOURS else ""
    return _ev(
        ticker,
        label="Next earnings date",
        as_of=fetched,
        source_name=source,
        text=f"Next earnings report scheduled for {day}{when}.",
        meta={"date": day, "hour": hour, **meta},
    )


def _from_finnhub(ticker: str, today: date, fetched: datetime) -> list[Evidence]:
    q = providers.finnhub_quote(ticker)
    prof = providers.finnhub_profile(ticker)
    quote_time = datetime.fromtimestamp(q["t"], UTC)
    shares = mathlib.from_millions(float(prof["shareOutstanding"]))
    meta = {
        "provider": "finnhub",
        "previous_close": q.get("pc"),
        "change": q.get("d"),
        "change_pct": q.get("dp"),
        "day_high": q.get("h"),
        "day_low": q.get("l"),
        "open": q.get("o"),
        "currency": prof.get("currency"),
    }
    evs = _price_and_cap(ticker, float(q["c"]), shares, quote_time, "Finnhub quote", meta)
    evs.append(_shares(ticker, shares, fetched, "Finnhub profile"))
    try:
        cal = providers.finnhub_earnings(
            ticker, today, today + timedelta(days=EARNINGS_LOOKAHEAD_DAYS)
        )
        upcoming = sorted((c for c in cal if c.get("date", "") >= today.isoformat()),
                          key=lambda c: c["date"])  # fmt: skip
        if upcoming:
            c = upcoming[0]
            est = {
                "eps_estimate": c.get("epsEstimate"),
                "revenue_estimate": c.get("revenueEstimate"),
            }
            evs.append(
                _earnings(ticker, c["date"], c.get("hour"), fetched, "Finnhub calendar", est)
            )
    except ProviderError as e:  # the calendar is optional
        log.warning("market: earnings calendar failed for %s: %s", ticker, e)
    return evs


def _from_yfinance(ticker: str, fetched: datetime) -> list[Evidence]:
    snap = providers.yfinance_snapshot(ticker)
    if not snap.get("shares"):
        raise ProviderError(f"yfinance: no share count for {ticker}")
    quote_time = datetime.fromisoformat(snap["quote_time"])
    meta = {"provider": "yfinance", "currency": snap.get("currency")}
    evs = _price_and_cap(ticker, float(snap["price"]), float(snap["shares"]), quote_time,
                         YF_SOURCE, meta)  # fmt: skip
    evs.append(_shares(ticker, float(snap["shares"]), fetched, YF_SOURCE))
    if snap.get("next_earnings"):
        evs.append(_earnings(ticker, snap["next_earnings"], None, fetched, YF_SOURCE, {}))
    return evs


def get_snapshot(
    ticker: str,
    *,
    use_cache: bool = True,
    now: datetime | None = None,
    audit_db: Path | None = None,
) -> list[Evidence]:
    """Market evidence for `ticker`: share price, market cap, shares outstanding and the next
    earnings date when known. Raises ToolError if both providers fail."""
    if not ticker:
        raise ToolError("market: no ticker")
    ticker = ticker.upper()
    s = get_settings()
    now = now or datetime.now(UTC)
    db = audit_db or s.AUDIT_DB_PATH
    evs = _read_cache(db, ticker, now, s.MARKET_CACHE_TTL_S) if use_cache else None
    if evs is None:
        try:
            evs = _from_finnhub(ticker, now.date(), now)
        except ProviderError as e:
            log.warning("market: Finnhub failed for %s (%s); falling back to yfinance", ticker, e)
            try:
                evs = _from_yfinance(ticker, now)
            except ProviderError as e2:
                raise ToolError(f"market: Finnhub failed ({e}); yfinance failed ({e2})") from e2
        if use_cache:
            _write_cache(db, ticker, evs, now)
    for ev, tmp in zip(evs, number_ids("mkt", len(evs)), strict=True):
        ev.id = tmp
    return evs
