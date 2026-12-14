"""Shared helpers for the LLM smoke scripts: list provider models, run a QueryPlan call."""

import time

import httpx
from langchain.chat_models import init_chat_model
from langchain_core.rate_limiters import InMemoryRateLimiter

from app.core.config import get_settings
from app.memo.schema import QueryPlan

QUESTION = (
    "Does NVDA's current valuation look stretched compared to the risks in their latest 10-Q?"
)
SYSTEM = (
    "Turn the user's equity research question into a QueryPlan. Pick the ticker symbol, "
    "fiscal year/period if stated, intent, tools (filings_kb, xbrl, market, news), metrics, "
    "up to 3 kb_queries, and an optional news_query. Set advice_requested if the user asks "
    "whether to buy/sell/hold. Leave refusal_reason null."
)


def list_models(provider: str) -> list[str]:
    s = get_settings()
    if provider == "groq":
        r = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {s.GROQ_API_KEY}"},
            timeout=15,
        )
        r.raise_for_status()
        return sorted(m["id"] for m in r.json()["data"])
    r = httpx.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": s.GOOGLE_API_KEY},
        params={"pageSize": 1000},
        timeout=15,
    )
    r.raise_for_status()
    return sorted(m["name"].removeprefix("models/") for m in r.json()["models"])


def plan_with(provider: str, model: str, method: str = "function_calling") -> None:
    s = get_settings()
    # Keys come from .env via Settings, not os.environ, so pass them explicitly.
    api_key = s.GROQ_API_KEY if provider == "groq" else s.GOOGLE_API_KEY
    llm = init_chat_model(
        model,
        model_provider=provider,
        api_key=api_key,
        temperature=0,
        max_tokens=800,
        timeout=60,
        max_retries=1,
        rate_limiter=InMemoryRateLimiter(requests_per_second=1, max_bucket_size=1),
    )
    t0 = time.perf_counter()
    try:
        out = llm.with_structured_output(QueryPlan, method=method, include_raw=True).invoke(
            [("system", SYSTEM), ("human", QUESTION)]
        )
    except Exception as e:  # smoke: report and keep going so every model/mode is tried
        print(f"[{provider}:{model}:{method}] FAILED {type(e).__module__}.{type(e).__name__}")
        print("  ", str(e)[:300])
        return
    ms = int((time.perf_counter() - t0) * 1000)
    usage = getattr(out["raw"], "usage_metadata", None)
    print(
        f"[{provider}:{model}:{method}] {ms} ms, usage={usage}, parsing_error={out['parsing_error']}"
    )
    print(
        "  QueryPlan:",
        out["parsed"].model_dump_json(exclude_defaults=True) if out["parsed"] else None,
    )
