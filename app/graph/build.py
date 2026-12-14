"""Graph wiring (SPEC.md, "Edges"). Two bounded loops: one tool retry, one writer repair.

Beyond the SPEC snippet (DECISIONS.md M3): a `fatal` state (planner down, no periods) routes to
finalize from plan or resolve_period, and `build_graph(overrides)` lets tests swap nodes.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.core.config import get_settings
from app.graph.nodes import NODES, Node, missing_tools
from app.graph.state import TOOL_NODES, GraphState

log = logging.getLogger(__name__)


def after_plan(state: GraphState) -> str:
    plan = state.get("plan")
    if state.get("fatal") or plan is None or plan.refusal_reason:
        return "finalize"
    return "resolve_period"


def fan_out(state: GraphState) -> list[Send] | str:
    if state.get("fatal"):
        return "finalize"
    tools = state.get("retried_tools") or state["plan"].tools  # type: ignore[union-attr]
    return [Send(t, state) for t in tools]


def after_gap_check(state: GraphState) -> str:
    missing = missing_tools(state["plan"], state.get("evidence") or [])  # type: ignore[arg-type]
    if missing and not state.get("retried_tools") and get_settings().MAX_TOOL_RETRIES > 0:
        return "retry"
    return "compute"


def after_verify(state: GraphState) -> str:
    v = state.get("verifier")
    if v is None or v.passed or state.get("repairs", 0) >= get_settings().MAX_REPAIRS:
        return "finalize"
    return "write"


def build_graph(overrides: dict[str, Node] | None = None) -> Any:
    nodes = {**NODES, **(overrides or {})}
    g = StateGraph(GraphState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_conditional_edges(
        "plan", after_plan, {"resolve_period": "resolve_period", "finalize": "finalize"}
    )
    g.add_conditional_edges("resolve_period", fan_out, [*TOOL_NODES, "finalize"])
    for t in TOOL_NODES:
        g.add_edge(t, "grade")
    g.add_edge("grade", "gap_check")
    g.add_conditional_edges(
        "gap_check", after_gap_check, {"retry": "retry_prep", "compute": "compute"}
    )
    g.add_conditional_edges("retry_prep", fan_out, list(TOOL_NODES))
    g.add_edge("compute", "write")
    g.add_edge("write", "verify")
    g.add_conditional_edges("verify", after_verify, {"write": "write", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile()


def warm_up() -> None:
    """Load the embedding and rerank models once (the first filings_kb call would otherwise
    spend ~1 s more inside its timeout). Failures are logged; the tool reports them later."""
    from app.tools import filings_kb

    try:
        filings_kb._embedder()
        if get_settings().RERANK:
            filings_kb._ranker()
    except Exception:  # warm-up is best effort
        log.exception("warm-up of filings_kb models failed")


@lru_cache
def get_graph(warm: bool = True) -> Any:
    if warm:
        warm_up()
    return build_graph()


def run(question: str, writer: str | None = None) -> GraphState:
    """Run the whole graph for one question; the final state (response in `response`).
    `writer` picks the writer chain ("gemini" default, "groq"; see config.writer_chain)."""
    return get_graph().invoke({"question": question, "repairs": 0, "writer": writer})
