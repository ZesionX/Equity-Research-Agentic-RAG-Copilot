"""Smoke: langchain-google-genai. Confirms model names exist and structured QueryPlan output works."""

from app.core.config import LLM_FALLBACKS, WRITER_CHAIN
from scripts.smoke._llm_common import list_models, plan_with

wanted = {
    c["model"] for c in [*LLM_FALLBACKS.values(), *WRITER_CHAIN] if c["provider"] == "google_genai"
}
available = list_models("google_genai")
for m in sorted(wanted):
    print(f"model {m}: {'OK' if m in available else 'MISSING'}")
print("gemini models (excl. 2.5):", [m for m in available if "gemini" in m and "2.5" not in m])
for m in sorted(wanted):
    if m in available:
        plan_with("google_genai", m)
