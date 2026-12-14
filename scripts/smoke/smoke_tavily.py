"""Smoke: tavily-python news search (one call; uses 1 API credit)."""

from tavily import TavilyClient

from app.core.config import get_settings

client = TavilyClient(api_key=get_settings().TAVILY_API_KEY)
res = client.search(
    "NVIDIA analyst rating change", topic="news", max_results=3, time_range="week"
)  # `days=` returned an undated tavily.com knowledge page; time_range returns dated news
for r in res.get("results", []):
    print(r.get("published_date"), "|", r.get("title", "")[:70], "|", r.get("url"))
print("keys on a result:", sorted(res["results"][0].keys()) if res.get("results") else "no results")
