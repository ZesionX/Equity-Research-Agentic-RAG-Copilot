"""Every external market/news call goes through here (hard rule 4): Finnhub, yfinance, Tavily.

Each call has a timeout and retries with exponential backoff on transient errors (timeouts,
connection errors, HTTP 429/5xx). Anything else (bad key, unknown symbol, quota exhausted)
raises ProviderError at once. Qdrant calls go through `app.ingest.index.qdrant_retry`.
The tools call these functions through the module (`providers.finnhub_quote(...)`), so unit
tests replace them with recorded responses.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, date
from functools import lru_cache
from typing import Any

import finnhub
import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import get_settings

log = logging.getLogger(__name__)

CALL_TIMEOUT_S = 8.0  # per HTTP call; the graph node enforces TOOL_TIMEOUT_S on the whole tool
ATTEMPTS = 2  # interactive path: one retry, then fall back or fail


class ProviderError(RuntimeError):
    """A provider call failed for good (after retries, or with a non-retryable error)."""


class TransientError(RuntimeError):
    """A retryable failure that the client library did not type (e.g. yfinance timeouts)."""


def _transient(e: BaseException) -> bool:
    if isinstance(e, TransientError | requests.Timeout | requests.ConnectionError):
        return True
    if isinstance(e, finnhub.FinnhubAPIException):
        return e.status_code == 429 or e.status_code >= 500
    if isinstance(e, finnhub.FinnhubRequestException):  # non-JSON body, e.g. a gateway page
        return True
    from tavily.errors import TimeoutError as TavilyTimeout

    return isinstance(e, TavilyTimeout)


_retry = retry(
    retry=retry_if_exception(_transient),
    stop=stop_after_attempt(ATTEMPTS),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)


def _call(name: str, fn, *args, **kwargs) -> Any:
    """Run a retried call; turn any final failure into ProviderError naming the call."""
    try:
        return _retry(fn)(*args, **kwargs)
    except ProviderError:
        raise
    except Exception as e:  # noqa: BLE001 - every failure becomes a ProviderError
        raise ProviderError(f"{name}: {type(e).__name__}: {e}") from e


# --------------------------------------------------------------------------- Finnhub
@lru_cache
def _finnhub() -> finnhub.Client:
    key = get_settings().FINNHUB_API_KEY
    if not key:
        raise ProviderError("FINNHUB_API_KEY is not set")
    client = finnhub.Client(api_key=key)
    client.DEFAULT_TIMEOUT = CALL_TIMEOUT_S
    return client


def finnhub_quote(ticker: str) -> dict[str, Any]:
    """/quote: c (price), pc, d, dp, h, l, o, t (quote time, unix seconds)."""
    q = _call("finnhub /quote", lambda: _finnhub().quote(ticker))
    if not q or not q.get("t") or not q.get("c"):  # Finnhub answers zeros for unknown symbols
        raise ProviderError(f"finnhub /quote: empty quote for {ticker}")
    return q


def finnhub_profile(ticker: str) -> dict[str, Any]:
    """/stock/profile2: shareOutstanding and marketCapitalization are in MILLIONS."""
    p = _call("finnhub /stock/profile2", lambda: _finnhub().company_profile2(symbol=ticker))
    if not p or not p.get("shareOutstanding"):
        raise ProviderError(f"finnhub /stock/profile2: no share count for {ticker}")
    return p


def finnhub_earnings(ticker: str, start: date, end: date) -> list[dict[str, Any]]:
    """/calendar/earnings rows (date, hour, epsEstimate, ...) between start and end."""
    res = _call(
        "finnhub /calendar/earnings",
        lambda: _finnhub().earnings_calendar(
            _from=start.isoformat(), to=end.isoformat(), symbol=ticker, international=False
        ),
    )
    return list((res or {}).get("earningsCalendar") or [])


def finnhub_company_news(ticker: str, start: date, end: date) -> list[dict[str, Any]]:
    """/company-news items: datetime (unix), headline, summary, source, url, id."""
    res = _call(
        "finnhub /company-news",
        lambda: _finnhub().company_news(ticker, _from=start.isoformat(), to=end.isoformat()),
    )
    return list(res or [])


# --------------------------------------------------------------------------- yfinance
def _yf_fetch(ticker: str) -> dict[str, Any]:
    import yfinance as yf

    t = yf.Ticker(ticker)
    fi = t.fast_info
    hist = t.history(period="1d", interval="1m", timeout=CALL_TIMEOUT_S)
    quote_time = hist.index[-1].to_pydatetime().astimezone(UTC) if len(hist) else None
    earnings = None
    try:  # the calendar endpoint is flaky; it is optional
        cal = t.calendar or {}
        dates = cal.get("Earnings Date") or []
        earnings = dates[0].isoformat() if dates else None
    except Exception as e:  # noqa: BLE001
        log.info("yfinance calendar failed for %s: %s", ticker, e)
    return {
        "price": float(fi.last_price) if fi.last_price else None,
        "shares": float(fi.shares) if fi.shares else None,
        "currency": fi.currency,
        "quote_time": quote_time.isoformat() if quote_time else None,
        "next_earnings": earnings,
    }


def _yf_with_timeout(ticker: str) -> dict[str, Any]:
    # yfinance has no timeout on fast_info/calendar; bound the whole fetch in a worker thread.
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(_yf_fetch, ticker).result(timeout=CALL_TIMEOUT_S * 2)
    except FutureTimeout as e:
        raise TransientError("yfinance timed out") from e
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def yfinance_snapshot(ticker: str) -> dict[str, Any]:
    """Unofficial fallback: price, shares (base units), last 1-minute bar time, next earnings."""
    snap = _call("yfinance", _yf_with_timeout, ticker)
    if not snap.get("price") or not snap.get("quote_time"):
        raise ProviderError(f"yfinance: no price or quote time for {ticker}")
    return snap


# --------------------------------------------------------------------------- Tavily
@lru_cache
def _tavily():
    from tavily import TavilyClient

    key = get_settings().TAVILY_API_KEY
    if not key:
        raise ProviderError("TAVILY_API_KEY is not set")
    return TavilyClient(api_key=key)


def tavily_news(query: str, start: date, max_results: int = 5) -> list[dict[str, Any]]:
    """One news search from `start` to today. `published_date` is RFC 1123 (or missing).

    Uses start_date, not days= (M0: days= returned an undated non-news page)."""
    res = _call(
        "tavily search",
        lambda: _tavily().search(
            query,
            topic="news",
            max_results=max_results,
            start_date=start.isoformat(),
            timeout=CALL_TIMEOUT_S,
        ),
    )
    return list((res or {}).get("results") or [])
