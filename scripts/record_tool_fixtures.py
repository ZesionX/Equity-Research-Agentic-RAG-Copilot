"""Record real provider responses for the M2 tool unit tests (tests/fixtures/tools/).

    python -m scripts.record_tool_fixtures

Calls go through app.tools.providers, so the fixtures have exactly the shape the tools see.
Uses ~8 Finnhub calls, 1 yfinance fetch and 1 Tavily credit. Responses carry no API keys.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.core.config import get_settings
from app.core.db import connect
from app.tools import providers
from app.tools.common import latest_filed

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "tools"
NEWS_NEWEST, NEWS_OLDEST = 25, 15  # trim long lists; keep both sides of the filing cut-off


def save(name: str, data) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")
    print("wrote", name)


def main() -> None:
    today = datetime.now(UTC).date()
    conn = connect(get_settings().FACTS_DB_PATH, read_only=True)
    meta = {"recorded_at": datetime.now(UTC).isoformat()}
    for t in ("NVDA", "JPM"):
        save(f"finnhub_quote_{t}.json", providers.finnhub_quote(t))
        save(f"finnhub_profile_{t}.json", providers.finnhub_profile(t))
        save(
            f"finnhub_earnings_{t}.json",
            providers.finnhub_earnings(t, today, today + timedelta(days=120)),
        )
    save("yfinance_NVDA.json", providers.yfinance_snapshot("NVDA"))

    # News: a 10-day window ending today, plus the real cut-off for the news filter tests.
    since = latest_filed(conn, "NVDA")
    meta["nvda_latest_filed"] = since.isoformat()
    start = min(since, today - timedelta(days=10))
    meta["news_from"] = start.isoformat()
    news = providers.finnhub_company_news("NVDA", start, today)
    news.sort(key=lambda n: n.get("datetime") or 0, reverse=True)
    keep = (
        news if len(news) <= NEWS_NEWEST + NEWS_OLDEST else news[:NEWS_NEWEST] + news[-NEWS_OLDEST:]
    )
    save("finnhub_news_NVDA.json", keep)
    save("tavily_news_NVDA.json", providers.tavily_news("NVIDIA analyst outlook", start, 8))
    save("_recording.json", meta)


if __name__ == "__main__":
    main()
