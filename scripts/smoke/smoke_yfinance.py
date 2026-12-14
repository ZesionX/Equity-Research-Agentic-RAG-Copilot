"""Smoke: yfinance fallback for price, market cap, volume, 52-week range, earnings date."""

import yfinance as yf

t = yf.Ticker("NVDA")
fi = t.fast_info
print("price:", fi.last_price, "currency:", fi.currency)
print("market_cap:", fi.market_cap, "shares:", fi.shares)
print("day volume:", fi.last_volume)
print("52w range:", fi.year_low, "-", fi.year_high)
hist = t.history(period="1d", interval="1m")
print("last bar time:", hist.index[-1] if len(hist) else "n/a")
try:
    print("calendar:", t.calendar)
except Exception as e:  # calendar is often flaky
    print("calendar error:", type(e).__name__, e)
