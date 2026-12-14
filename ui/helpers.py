"""Pure helpers for the Streamlit UI (no Streamlit import, so they unit-test offline).

The UI works on the API's JSON: evidence items are plain dicts here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TZ = "Asia/Kolkata"
SECTIONS = (
    ("bull_case", "Bull case"),
    ("bear_case", "Bear case"),
    ("recent_catalysts", "Recent catalysts"),
    ("contradictions_gaps", "Contradictions and gaps"),
)
KIND_NAMES = {
    "xbrl_fact": "SEC XBRL fact",
    "computed": "Computed",
    "market": "Market data",
    "filing_chunk": "Filing excerpt",
    "news": "News",
    "gap": "Data gap",
}
EXAMPLES = (
    "Does NVDA's current valuation look stretched compared to the risks in their latest 10-Q?",
    "How did Microsoft's operating margin change year over year in the latest quarter?",
    "What does JPMorgan's latest filing say about credit risk, and what's its market cap?",
    "Does Broadcom have net cash or net debt, and what is its free cash flow yield?",
)


def zone(tz_name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name or DEFAULT_TZ)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo(DEFAULT_TZ)


def parse_ts(value: str | datetime) -> datetime:
    ts = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return ts if ts.tzinfo else ts.replace(tzinfo=ZoneInfo("UTC"))


def as_of_badge(value: str | datetime, tz_name: str | None, now: datetime | None = None) -> str:
    """'as of 14:05 IST' in the user's timezone; the date is added when it is not today."""
    tz = zone(tz_name)
    local = parse_ts(value).astimezone(tz)
    today = (now or datetime.now(tz)).astimezone(tz).date()
    clock = local.strftime("%H:%M %Z")
    if local.date() == today:
        return f"as of {clock}"
    return f"as of {local.strftime('%b')} {local.day}, {clock}"


def fmt_ts(value: str | datetime, tz_name: str | None) -> str:
    local = parse_ts(value).astimezone(zone(tz_name))
    return f"{local.strftime('%Y-%m-%d %H:%M %Z')}"


def md(text: str | None) -> str:
    """Escape text for st.markdown: '$' starts LaTeX there, and figures are full of dollars."""
    return (text or "").replace("\\", "\\\\").replace("$", "\\$")


def market_badge(ids: list[str], by_id: dict[str, dict], tz_name: str | None) -> str | None:
    """Badge for the oldest market quote among the cited items (None if none is market data)."""
    stamps = [by_id[i]["as_of"] for i in ids if by_id.get(i, {}).get("kind") == "market"]
    if not stamps:
        return None
    return as_of_badge(min(stamps, key=parse_ts), tz_name)


def evidence_lines(ev: dict[str, Any], by_id: dict[str, dict], tz_name: str | None) -> list[str]:
    """Markdown lines describing one evidence item (the chip's panel)."""
    kind = ev.get("kind", "")
    lines = [f"**{ev['id']} · {md(ev.get('label'))}**", f"_{KIND_NAMES.get(kind, kind)}_"]
    if ev.get("display"):
        lines.append(f"Value: **{md(ev['display'])}**")
    if ev.get("period"):
        lines.append(f"Period: {md(ev['period'])}")
    if kind == "market":
        lines.append(f"Quoted: {as_of_badge(ev['as_of'], tz_name)}")
    elif kind != "gap":
        lines.append(f"As of: {fmt_ts(ev['as_of'], tz_name)}")
    if kind != "gap":
        lines.append(f"Source: {md(ev.get('source_name'))}")
    if ev.get("formula"):
        lines.append(f"Formula: `{ev['formula']}`")
        for i in ev.get("inputs") or []:
            src = by_id.get(i)
            if src is not None:
                lines.append(f"- {i}: {md(src.get('label'))} = {md(src.get('display') or '-')}")
        meta = ev.get("meta") or {}
        flags = [f for f in ("approximate", "derived") if meta.get(f)]
        if flags:
            lines.append(f"Flags: {', '.join(flags)}")
    if ev.get("text"):
        lines.append(f"> {md(ev['text'])}")
    if ev.get("citation_url"):
        lines.append(f"[Open source]({ev['citation_url']})")
    return lines


def trace_rows(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trace entries with start offsets in seconds from the first node, in start order."""
    if not trace:
        return []
    t0 = min(t.get("started", 0) for t in trace)
    return [
        {
            "node": t.get("node"),
            "start_s": round(t.get("started", 0) - t0, 2),
            "ms": t.get("ms"),
            "note": t.get("note") or "",
        }
        for t in sorted(trace, key=lambda t: t.get("started", 0))
    ]


def ticker_line(row: dict[str, Any]) -> str:
    if not row.get("period_label"):
        return f"**{row['ticker']}**: no filings loaded"
    return f"**{row['ticker']}**: {row['period_label']} ({row['form']}, filed {row['filed_date']})"
