"""Smoke: langgraph StateGraph with Send fan-out into parallel nodes and an operator.add reducer."""

import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


class S(TypedDict, total=False):
    tools: list[str]
    out: Annotated[list[str], operator.add]


def make_tool(name: str):
    def tool(state: S) -> dict:
        time.sleep(0.5)
        return {"out": [f"{name}@{time.perf_counter():.2f}"]}

    return tool


g = StateGraph(S)
g.add_node("plan", lambda s: {"tools": ["a", "b", "c"]})
for t in ("a", "b", "c"):
    g.add_node(t, make_tool(t))
    g.add_edge(t, "join")
g.add_node("join", lambda s: {})
g.add_edge(START, "plan")
g.add_conditional_edges("plan", lambda s: [Send(t, s) for t in s["tools"]], ["a", "b", "c"])
g.add_edge("join", END)
t0 = time.perf_counter()
result = g.compile().invoke({})
print("out:", sorted(result["out"]), f"elapsed={time.perf_counter() - t0:.2f}s (parallel if ~0.5s)")
