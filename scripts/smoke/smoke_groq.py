"""Smoke: langchain-groq. Confirms model names exist and structured QueryPlan output works."""

from app.core.config import LLM_ROLES, WRITER_CHAIN
from scripts.smoke._llm_common import list_models, plan_with

wanted = {c["model"] for c in [*LLM_ROLES.values(), *WRITER_CHAIN] if c["provider"] == "groq"}
available = list_models("groq")
for m in sorted(wanted):
    print(f"model {m}: {'OK' if m in available else 'MISSING'}")
print("groq models with 'gpt-oss':", [m for m in available if "gpt-oss" in m])
for m in sorted(wanted):
    for method in ("function_calling", "json_schema"):
        plan_with("groq", m, method)
