"""Settings, LLM role routing and YAML config loaders.

Secrets come from .env; every other setting has a default here (SPEC.md, "Configuration").
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"

SEC_IDENTITY_PLACEHOLDER = "Your Name your.email@example.com"

# Windows without Developer Mode cannot symlink; HF cache still works, so silence the warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Secrets (.env); repr=False keeps them out of reprs (pytest failure output, logs)
    GROQ_API_KEY: str = Field("", repr=False)
    GOOGLE_API_KEY: str = Field("", repr=False)
    FINNHUB_API_KEY: str = Field("", repr=False)
    TAVILY_API_KEY: str = Field("", repr=False)
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = Field("", repr=False)
    SEC_IDENTITY: str = Field("", repr=False)
    ADMIN_API_KEY: str = Field("change-me", repr=False)
    API_BASE_URL: str = "http://localhost:8000"
    LANGFUSE_PUBLIC_KEY: str = Field("", repr=False)
    LANGFUSE_SECRET_KEY: str = Field("", repr=False)
    LANGFUSE_HOST: str = ""

    # Defaults
    FACTS_DB_PATH: Path = ROOT / "data" / "facts.db"
    AUDIT_DB_PATH: Path = ROOT / "data" / "audit.db"
    CACHE_DIR: Path = ROOT / "data" / "cache"
    QDRANT_COLLECTION: str = "filings_v1"
    DENSE_MODEL: str = "BAAI/bge-small-en-v1.5"
    DENSE_DIM: int = 384
    SPARSE_MODEL: str = "Qdrant/bm25"
    RERANK_MODEL: str = "ms-marco-MiniLM-L-12-v2"
    PREFETCH_K: int = 40
    RERANK_K: int = 6
    RERANK_CANDIDATES: int = 20  # top fused hits FlashRank scores per query (latency)
    RERANK_BATCH: int = 1  # passages per FlashRank call: bounds peak memory (DECISIONS.md M6)
    RERANK: bool = True  # False on the 0.1-CPU hosted demo: keep the hybrid RRF order (M6)
    MARKET_CACHE_TTL_S: int = 300
    NEWS_MAX_ITEMS: int = 15
    MAX_TOOL_RETRIES: int = 1
    MAX_REPAIRS: int = 1
    TOOL_TIMEOUT_S: float = 15.0
    STREAMLIT_ORIGIN: str = "http://localhost:8501"
    ASK_TIMEOUT_S: float = 60.0  # overall /ask budget (SPEC.md, "Endpoints")
    ASK_WORKERS: int = 4  # threads running graphs; a timed-out graph keeps its thread

    def sec_identity_ok(self) -> bool:
        ident = self.SEC_IDENTITY.strip()
        return bool(ident) and ident != SEC_IDENTITY_PLACEHOLDER and "@" in ident


@lru_cache
def get_settings() -> Settings:
    return Settings()


# --- LLM roles (SPEC.md, "LLM roles"). Confirm model names in each console during M0. ---
LLM_ROLES: dict[str, dict[str, Any]] = {
    "planner": {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
        "structured_method": "json_schema",  # function_calling: Groq 400 tool_use_failed
        "temperature": 0.0,
        # gpt-oss reasoning tokens count against max_tokens: at 800 the planner hit
        # "max completion tokens reached" (400 json_validate_failed). DECISIONS.md M3.
        "max_tokens": 1500,
        "reasoning_effort": "low",  # Groq only
    },
    "grader": {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
        "structured_method": "json_schema",  # function_calling: Groq 400 tool_use_failed
        "temperature": 0.0,
        "max_tokens": 1500,
        "reasoning_effort": "low",  # Groq only
    },
}

# One fallback each, attached with .with_fallbacks()
LLM_FALLBACKS: dict[str, dict[str, Any]] = {
    "planner": {"provider": "google_genai", "model": "gemini-3.5-flash-lite"},
    "grader": {"provider": "google_genai", "model": "gemini-3.5-flash-lite"},
}

# Ordered writer chain, walked step by step by write_memo().
WRITER_CHAIN: list[dict[str, Any]] = [
    {
        "provider": "google_genai",
        "model": "gemini-3.6-flash",  # 3.8 not offered on this key (AI Studio, 2026-12-10)
        "reasoning_effort": "low",  # thinking tokens count against max_tokens
        "temperature": 0.2,
        "timeout_s": 25,  # healthy calls take 5-10 s; a hung one falls through
        "max_input_tokens": 12000,
        "max_tokens": 3000,
    },
    {
        "provider": "google_genai",
        "model": "gemini-3.5-flash-lite",
        "reasoning_effort": "low",  # thinking tokens count against max_tokens
        "temperature": 0.2,
        "timeout_s": 25,  # healthy calls take 5-10 s; a hung one falls through
        "max_input_tokens": 12000,
        "max_tokens": 3000,
    },
    {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "structured_method": "json_schema",  # function_calling: Groq 400 tool_use_failed
        "reasoning_effort": "low",  # gpt-oss reasoning counts against max_tokens (M3)
        "temperature": 0.2,
        "max_input_tokens": 4500,
        "max_tokens": 2500,
        "marks_partial": True,
    },
]

WRITERS = ("gemini", "groq")


def writer_chain(writer: str | None) -> list[dict[str, Any]]:
    """The writer chain for an eval option: "gemini" (or None) is the full WRITER_CHAIN;
    "groq" is only its Groq step, not marked partial since it is the chosen writer."""
    if writer in (None, "gemini"):
        return WRITER_CHAIN
    if writer == "groq":
        return [{**s, "marks_partial": False} for s in WRITER_CHAIN if s["provider"] == "groq"]
    raise ValueError(f"unknown writer {writer!r}; expected one of {WRITERS}")


# --- Rate limits (free tier, read from the consoles on 2026-12-10) ---
# Published account limits, per model:
#   groq  openai/gpt-oss-20b, openai/gpt-oss-120b: 30 RPM, 1K RPD, 8K TPM, 200K TPD
#   gemini-3.6-flash:      5 RPM, 20 RPD, 250K TPM
#   gemini-3.5-flash-lite: 15 RPM, 500 RPD, 250K TPM
# Gemini limits are per model, so limiters are keyed by model (not one per provider).
# Each limiter runs at ~80% of the published RPM. InMemoryRateLimiter only caps requests;
# Groq's 8K TPM is protected by the token budgets (planner 1.5K, grader 4K, Groq writer 4.5K in).
RATE_LIMITS: dict[str, dict[str, float]] = {
    "openai/gpt-oss-20b": {"requests_per_second": 0.4, "max_bucket_size": 2},  # 24 RPM
    "openai/gpt-oss-120b": {"requests_per_second": 0.4, "max_bucket_size": 2},  # 24 RPM
    "gemini-3.6-flash": {"requests_per_second": 4 / 60, "max_bucket_size": 1},  # 4 RPM
    "gemini-3.5-flash-lite": {"requests_per_second": 0.2, "max_bucket_size": 1},  # 12 RPM
}
# Requests per day, used to warn before a run (e.g. the eval) would exhaust a daily quota.
DAILY_REQUEST_LIMITS: dict[str, int] = {
    "openai/gpt-oss-20b": 1000,
    "openai/gpt-oss-120b": 1000,
    "gemini-3.6-flash": 20,
    "gemini-3.5-flash-lite": 500,
}


# --- YAML config ---
@lru_cache
def load_universe() -> dict[str, str]:
    """Ticker -> profile name ('standard' unless set)."""
    data = yaml.safe_load((CONFIG_DIR / "universe.yaml").read_text(encoding="utf-8"))
    return {row["ticker"].upper(): row.get("profile", "standard") for row in data["tickers"]}


@lru_cache
def load_company_names() -> dict[str, list[str]]:
    """Ticker -> names news uses for the company (universe.yaml `names`, may be empty)."""
    data = yaml.safe_load((CONFIG_DIR / "universe.yaml").read_text(encoding="utf-8"))
    return {row["ticker"].upper(): list(row.get("names") or []) for row in data["tickers"]}


@lru_cache
def load_metrics_config() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "metrics.yaml").read_text(encoding="utf-8"))


def metric_concepts(
    metric: str, profile: str = "standard", cfg: dict[str, Any] | None = None
) -> list[str]:
    """Ordered XBRL concepts for a base metric under a profile: the profile's override (or
    extra_facts entry) replaces the standard list. Empty if the metric is not configured."""
    cfg = cfg or load_metrics_config()
    prof = cfg.get("profiles", {}).get(profile, {}) if profile != "standard" else {}
    for key in ("overrides", "extra_facts"):
        if metric in (prof.get(key) or {}):
            return list(prof[key][metric])
    return list(cfg.get("standard", {}).get(metric, []))


def not_meaningful(profile: str, cfg: dict[str, Any] | None = None) -> set[str]:
    cfg = cfg or load_metrics_config()
    return set(cfg.get("profiles", {}).get(profile, {}).get("not_meaningful", []))
