"""Pydantic models shared by tools, graph, writer and verifier (SPEC.md, "Data schemas")."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MetricName = Literal[
    "revenue",
    "revenue_growth_yoy",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "eps_diluted",
    "eps_growth_yoy",
    "pe_ttm",
    "ps_ttm",
    "fcf_ttm",
    "fcf_yield",
    "net_cash",
    "price",
    "market_cap",
]
Intent = Literal[
    "valuation_vs_risk", "growth", "profitability", "risk_review", "catalysts", "general"
]
ToolName = Literal["filings_kb", "xbrl", "market", "news"]
# Narrative section codes in the Qdrant payload (app/ingest/sections.py SECTION_CODES).
SectionCode = Literal["EX-99.1", "Item 1", "Item 1A", "Item 2", "Item 7", "Item 7A"]
# Section names an LLM may write instead of codes -> the codes they mean.
SECTION_ALIASES: dict[str, list[str]] = {
    "business": ["Item 1"],
    "risk factors": ["Item 1A"],
    "risks": ["Item 1A"],
    "md&a": ["Item 7", "Item 2"],
    "mda": ["Item 7", "Item 2"],
    "management's discussion and analysis": ["Item 7", "Item 2"],
    "market risk": ["Item 7A"],
    "quantitative and qualitative disclosures about market risk": ["Item 7A"],
    "earnings release": ["EX-99.1"],
    "press release": ["EX-99.1"],
    "exhibit 99.1": ["EX-99.1"],
}
_SECTION_CODES = {c.lower(): c for c in SectionCode.__args__}


class QueryPlan(BaseModel):
    ticker: str | None = None  # None when the question names no company
    fiscal_year: int | None = None
    fiscal_period: Literal["Q1", "Q2", "Q3", "Q4", "FY"] | None = None
    intent: Intent = "general"
    advice_requested: bool = False  # true if the user asked buy/sell/hold
    tools: list[ToolName] = Field(default_factory=list)
    metrics: list[MetricName] = Field(default_factory=list)
    kb_queries: list[str] = Field(default_factory=list, max_length=3)
    kb_sections: list[SectionCode] = Field(default_factory=list)  # e.g. ["Item 1A"]
    news_query: str | None = None
    refusal_reason: str | None = None  # set by plan's code scope check; routes to finalize
    notes: list[str] = Field(default_factory=list)

    @field_validator("kb_sections", mode="before")
    @classmethod
    def _normalise_sections(cls, v: object) -> object:
        """Map names ("Risk Factors", "item 1a") to codes; drop anything unrecognised, since
        an unknown section would only filter out every chunk."""
        if not isinstance(v, list):
            return v
        out: list[str] = []
        for raw in v:
            key = " ".join(str(raw).replace("\u2019", "'").split()).lower()
            key = key.removeprefix("part i, ").removeprefix("part ii, ")
            codes = [_SECTION_CODES[key]] if key in _SECTION_CODES else SECTION_ALIASES.get(key, [])
            out += [c for c in codes if c not in out]
        return out


class Evidence(BaseModel):
    id: str  # "E7", assigned in grade
    kind: Literal["filing_chunk", "xbrl_fact", "market", "news", "computed", "gap"]
    ticker: str
    label: str  # "Revenue, FY2026 Q3"
    value: float | None = None  # full precision, base units (USD, %, x)
    unit: str | None = None  # "USD" | "pct" | "x" | "USD/share" | "shares"
    display: str | None = None  # "$57.01B", "73.6%", "45.2x"
    period: str | None = None  # "FY2026 Q3" | "TTM to FY2026 Q3"
    as_of: datetime
    source_name: str  # "SEC 10-Q", "Finnhub quote", "Reuters via Finnhub"
    citation_url: str | None = None
    text: str | None = None  # chunk or news snippet, at most 800 chars
    inputs: list[str] = Field(default_factory=list)  # for computed: input evidence ids
    formula: str | None = None  # for computed: "gross_profit[E3] / revenue[E2]"
    meta: dict = Field(default_factory=dict)


class Claim(BaseModel):
    text: str
    evidence_ids: list[str] = Field(min_length=1)


class MetricLine(BaseModel):
    name: str
    display_value: str  # copied verbatim from Evidence.display
    evidence_id: str


class Memo(BaseModel):
    ticker: str
    question: str
    key_metrics: list[MetricLine]
    bull_case: list[Claim] = Field(max_length=5)
    bear_case: list[Claim] = Field(max_length=5)
    recent_catalysts: list[Claim] = Field(max_length=5)
    contradictions_gaps: list[Claim] = Field(max_length=6)


class VerifierFailure(BaseModel):
    location: str  # "bull_case[2]"
    token: str | None = None  # the number as written
    reason: str


class VerifierReport(BaseModel):
    passed: bool
    failures: list[VerifierFailure] = Field(default_factory=list)
    removed_claims: list[str] = Field(default_factory=list)


Status = Literal["ok", "partial", "refused", "error"]


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)

    @field_validator("question", mode="before")
    @classmethod
    def _strip(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v


class AskResponse(BaseModel):
    audit_id: int
    status: Status
    note: str | None = None  # advice note, refusal reason, or partial-data warning
    memo: Memo | None = None
    evidence: list[Evidence] = Field(default_factory=list)  # only items cited by the memo
    plan: QueryPlan | None = None
    verifier: VerifierReport | None = None
    trace: list[dict] = Field(default_factory=list)  # node, started, ms, note
    errors: list[str] = Field(default_factory=list)  # not in SPEC: tool/LLM errors (DECISIONS M5)
    disclaimer: str
