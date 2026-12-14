"""Streamlit UI: a thin client over the API (SPEC.md, "Streamlit app").

Run: streamlit run ui/streamlit_app.py   (API_BASE_URL from the environment, .env or st.secrets)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # `ui` importable under streamlit

from ui.helpers import (  # noqa: E402
    EXAMPLES,
    SECTIONS,
    evidence_lines,
    market_badge,
    md,
    ticker_line,
    trace_rows,
)

ASK_TIMEOUT_S = 90  # the API stops a question at 60 s; leave room for the response
WAKE_PROBE_S = 4  # a /health slower than this means a sleeping free-tier host


def api_base() -> str:
    url = os.environ.get("API_BASE_URL")
    if not url:
        try:
            from dotenv import dotenv_values

            url = dotenv_values(Path(__file__).resolve().parents[1] / ".env").get("API_BASE_URL")
        except ImportError:
            url = None
    if not url:
        try:
            url = st.secrets.get("API_BASE_URL")
        except Exception:  # no secrets.toml
            url = None
    return (url or "http://localhost:8000").rstrip("/")


API = api_base()


def user_tz() -> str | None:
    try:
        return st.context.timezone
    except Exception:
        return None


# --------------------------------------------------------------------------- API calls
def check_health() -> dict[str, Any] | None:
    """First /health of the session; a slow answer means the free host is waking up."""
    if "health" in st.session_state:
        return st.session_state["health"]
    health = None
    try:
        health = httpx.get(f"{API}/health", timeout=WAKE_PROBE_S).json()
    except httpx.TimeoutException:
        with st.spinner("Waking up the server, about a minute..."):
            try:
                health = httpx.get(f"{API}/health", timeout=120).json()
            except httpx.HTTPError:
                health = None
    except httpx.HTTPError:
        health = None
    if health is not None:
        st.session_state["health"] = health
    return health


@st.cache_data(ttl=600, show_spinner=False)
def get_tickers(api: str) -> list[dict[str, Any]]:
    return httpx.get(f"{api}/tickers", timeout=30).raise_for_status().json()


def ask(question: str) -> dict[str, Any]:
    r = httpx.post(f"{API}/ask", json={"question": question}, timeout=ASK_TIMEOUT_S)
    if r.status_code == 422:
        return {"_client_error": "The question must be 2 to 1,000 characters."}
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------- rendering
def chips(ids: list[str], by_id: dict[str, dict], key: str) -> None:
    """One popover chip per evidence ID: click to see the item's details and source."""
    tz = user_tz()
    row = st.container(horizontal=True, gap="small")
    for n, i in enumerate(ids):
        ev = by_id.get(i)
        with row.popover(i, key=f"{key}-{n}-{i}", type="tertiary"):
            if ev is None:
                st.write(f"{i} is not in the evidence list.")
            else:
                st.markdown("  \n".join(evidence_lines(ev, by_id, tz)))


def render_key_metrics(memo: dict, by_id: dict[str, dict]) -> None:
    lines = memo.get("key_metrics") or []
    if not lines:
        return
    st.subheader("Key metrics")
    tz = user_tz()
    head = st.columns([4, 3, 3])
    head[0].caption("Metric")
    head[1].caption("Value")
    head[2].caption("Evidence")
    for n, line in enumerate(lines):
        c = st.columns([4, 3, 3], vertical_alignment="center")
        c[0].markdown(md(line["name"]))
        c[1].markdown(f"**{md(line['display_value'])}**")
        badge = market_badge([line["evidence_id"]], by_id, tz)
        if badge:
            c[1].badge(badge, icon=":material/schedule:", color="gray")
        with c[2]:
            chips([line["evidence_id"]], by_id, f"km-{n}")


def render_claims(memo: dict, by_id: dict[str, dict]) -> None:
    tz = user_tz()
    for field, title in SECTIONS:
        claims = memo.get(field) or []
        st.subheader(title)
        if not claims:
            st.caption("Nothing to report.")
            continue
        for n, claim in enumerate(claims):
            with st.container(border=True):
                st.markdown(md(claim["text"]))
                badge = market_badge(claim["evidence_ids"], by_id, tz)
                if badge:
                    st.badge(badge, icon=":material/schedule:", color="gray")
                chips(claim["evidence_ids"], by_id, f"{field}-{n}")


def render_how_built(res: dict) -> None:
    with st.expander("How this answer was built", expanded=False):
        st.caption(f"Audit id {res.get('audit_id')} · {API}/audit/{res.get('audit_id')}")
        st.markdown("**Plan**")
        st.json(res.get("plan") or {}, expanded=False)
        st.markdown("**Trace**")
        rows = trace_rows(res.get("trace") or [])
        if rows:
            st.dataframe(rows, hide_index=True)
        st.markdown("**Verifier**")
        st.json(res.get("verifier") or {}, expanded=False)
        if res.get("errors"):
            st.markdown("**Errors**")
            for e in res["errors"]:
                st.text(e)


def render_result(res: dict) -> None:
    if res.get("_client_error"):
        st.error(res["_client_error"])
        return
    status, note = res.get("status"), res.get("note")
    if status == "refused":
        st.warning(note or "The question is out of scope.")
    elif status == "error":
        st.error(note or "The request failed.")
    elif note:
        st.info(note)
    memo = res.get("memo")
    if memo:
        by_id = {e["id"]: e for e in res.get("evidence") or []}
        st.header(f"{memo['ticker']}: research memo")
        if status == "partial":
            st.caption("Partial answer: some data was missing or removed (see the note).")
        render_key_metrics(memo, by_id)
        render_claims(memo, by_id)
    render_how_built(res)


# --------------------------------------------------------------------------- page
def set_question(q: str) -> None:
    st.session_state["question"] = q


def main() -> None:
    st.set_page_config(page_title="Equity Research Copilot", layout="wide")
    st.title("Equity Research Copilot")
    st.caption("Answers one question about one US large cap, citing SEC filings and live quotes.")

    health = check_health()
    with st.sidebar:
        if health is None:
            st.error(f"API not reachable at {API}")
        elif health.get("status") != "ok":
            st.warning(
                f"API degraded: Qdrant {'ok' if health.get('qdrant_ok') else 'down'}, "
                f"facts.db {'ok' if health.get('facts_db_ok') else 'missing'}"
            )
        st.subheader("Covered tickers")
        try:
            for row in get_tickers(API):
                st.markdown(ticker_line(row))
        except httpx.HTTPError:
            st.caption("Ticker list unavailable.")
        st.subheader("Examples")
        for n, q in enumerate(EXAMPLES):
            st.button(q, key=f"ex-{n}", on_click=set_question, args=(q,), width="stretch")

    st.text_area(
        "Question",
        key="question",
        height=90,
        max_chars=1000,
        placeholder="Does NVDA's valuation look stretched given the risks in its latest 10-Q?",
    )
    if st.button("Run", key="run", type="primary", disabled=health is None):
        q = (st.session_state.get("question") or "").strip()
        t0 = time.perf_counter()
        with st.spinner("Reading filings, quotes and news... (usually 30-60 s)"):
            try:
                st.session_state["result"] = ask(q)
                st.session_state["elapsed"] = time.perf_counter() - t0
            except httpx.TimeoutException:
                st.session_state["result"] = {"_client_error": "The API did not answer in time."}
            except httpx.HTTPError as e:
                st.session_state["result"] = {"_client_error": f"API error: {e}"}

    res = st.session_state.get("result")
    if res:
        if "elapsed" in st.session_state and not res.get("_client_error"):
            st.caption(f"Answered in {st.session_state['elapsed']:.0f} s · status {res['status']}")
        render_result(res)
        st.divider()
        st.caption(res.get("disclaimer") or "For research and education only.")
    else:
        st.divider()
        st.caption("For research and education only. Not investment advice.")


main()
