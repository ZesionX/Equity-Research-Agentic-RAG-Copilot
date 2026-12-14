"""Graph state (SPEC.md, "LangGraph workflow" / State).

Fields beyond the SPEC (DECISIONS.md M3): `news_since`, `retry_inputs`, `raw_seen`,
`failed_tools`, `llm_calls`, `fatal`, `status`, `note`, `response`; M6: `verifier_first`, `writer`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from app.memo.schema import Evidence, Memo, QueryPlan, VerifierReport

TOOL_NODES = ("filings_kb", "xbrl", "market", "news")


class ResolvedPeriod(TypedDict):
    fiscal_year: int
    fiscal_period: str  # Q1 | Q2 | Q3 | Q4 | FY
    period_end: str
    accession_no: str | None


class GraphState(TypedDict, total=False):
    question: str
    plan: QueryPlan | None
    period: ResolvedPeriod
    latest_filed: str  # ISO date of the latest 10-K/10-Q filing
    news_since: str  # ISO date news must be after: latest_filed, or 30 days earlier on retry
    raw_evidence: Annotated[list[Evidence], operator.add]  # tools append in parallel
    raw_seen: int  # raw_evidence items already graded (the retry pass grades only new ones)
    evidence: list[Evidence]  # graded, with final ids E1..En
    gaps: list[str]
    retried_tools: list[str]
    retry_inputs: dict[str, dict[str, Any]]  # tool -> broadened inputs for the retry pass
    failed_tools: Annotated[list[str], operator.add]  # tools that raised or timed out
    memo: Memo | None
    memo_meta: dict[str, Any]  # writer step info (model, partial) from write_memo (M4)
    verifier: VerifierReport | None
    verifier_first: VerifierReport | None  # the first write's report (eval: first-write pass rate)
    writer: str | None  # "gemini" (default) | "groq": which writer chain to run (eval --writer)
    repairs: int
    trace: Annotated[list[dict], operator.add]  # {node, started, ms, note}
    errors: Annotated[list[str], operator.add]
    llm_calls: Annotated[list[dict], operator.add]  # router call records for the audit row
    fatal: str | None  # a node that cannot continue (planner down, no periods): to finalize
    status: str  # ok | partial | refused | error (set by finalize)
    note: str | None
    response: dict[str, Any]  # AskResponse fields, without audit_id (M5 adds it)
