"""Smoke: finnhub-python /quote, /stock/profile2, /calendar/earnings, /company-news. Confirms units."""

from datetime import UTC, date, datetime, timedelta

import finnhub

from app.core.config import get_settings

c = finnhub.Client(api_key=get_settings().FINNHUB_API_KEY)
q = c.quote("NVDA")
print("quote:", q, "| quote time:", datetime.fromtimestamp(q["t"], UTC).isoformat())
p = c.company_profile2(symbol="NVDA")
print(
    "profile2 marketCapitalization:",
    p.get("marketCapitalization"),
    "shareOutstanding:",
    p.get("shareOutstanding"),
)
print(
    "implied price (mcap/shares):",
    round(p["marketCapitalization"] / p["shareOutstanding"], 2),
    "vs quote",
    q["c"],
    "-> both in millions",
)
today = date.today()
cal = c.earnings_calendar(
    _from=today.isoformat(),
    to=(today + timedelta(days=120)).isoformat(),
    symbol="NVDA",
    international=False,
)
print("next earnings:", [(e["date"], e.get("hour")) for e in cal.get("earningsCalendar", [])][:2])
news = c.company_news("NVDA", _from=(today - timedelta(days=7)).isoformat(), to=today.isoformat())
print(
    f"company news last 7d: {len(news)} items; first:",
    news[0]["headline"][:80] if news else None,
    "| datetime:",
    datetime.fromtimestamp(news[0]["datetime"], UTC).isoformat() if news else None,
)
