"""Numeric verifier (SPEC.md, "Verifier algorithm").

`verify(memo, evidence, period)` checks every claim and key-metric line:

1. structure: a claim cites at least one ID, every cited ID exists, a `MetricLine` copies its
   evidence's `display` exactly;
2. number tokens ($, digits with commas/decimals, suffix B/M/K/T/%/x/bps or billion/million/...)
   are pulled from the claim text, after removing what is not a figure: dates and times, years
   1990-2100, fiscal labels (Q3, FY2026), ordinals, item numbers, form names, "3-month" and the
   digits of evidence IDs; plain integers up to 12 with no unit are counts ("4 quarters");
3. each token is normalised to base units and must match a cited item of the same unit family
   within tolerance: half a unit of its last written digit or 0.5% relative, whichever is larger
   (sign ignored: "a loss of $1.20B" may cite -$1.20B); a news, filing chunk or gap item supports
   a token only if the exact token text appears in it;
4. advice language (guardrails);
5. period: a cited `xbrl_fact` or `computed` item must belong to the requested period, its
   prior-year comparison or its TTM window.

Market staleness never fails a claim: `stale_market()` lists the cited market items older than
one trading day so the verify node can add a gap line.
`remove_failing()` drops failing claims after the last repair pass.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from app.memo.guardrails import advice_violation
from app.memo.schema import Claim, Evidence, Memo, VerifierFailure, VerifierReport
from app.tools.common import FiscalPeriod, as_fiscal_period
from app.tools.xbrl import ttm_quarters

ET = ZoneInfo("America/New_York")
SECTIONS = ("bull_case", "bear_case", "recent_catalysts", "contradictions_gaps")
REL_TOL = 0.005
REMOVED_LINE = "A statement was removed because its figure could not be traced to a source."

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b\.?"
)
_DATES = re.compile(  # case-sensitive: "may 12x" is not a date
    rf"\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}}\b)?"  # Dec 9, 2026
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:,?\s+\d{{4}}\b)?"  # 9 Dec 2026
)
_NOT_FIGURES = re.compile(
    "|".join(
        [
            r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?)?",  # ISO date [time]
            r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",  # 12/09/2026
            r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?",  # times (and 10:1 ratios)
            r"\b(?:10-K|10-Q|8-K|20-F|6-K|S-1|DEF 14A|EX-\d+(?:\.\d+)?)(?:/A)?\b",  # forms
            r"\bItem\s+\d+[A-Z]?\b",  # Item 1A
            r"\b\d+(?:st|nd|rd|th)\b",  # ordinals
            r"\b\d+-(?:month|week|year|day|quarter)s?\b",  # 9-month
        ]
    ),
    re.IGNORECASE,
)
_TOKEN = re.compile(
    r"(?<![\w.$\-−])(?P<neg>[-−])?(?P<cur>\$)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<suf>bps|billion|million|trillion|thousand|bn|[BMKT]|%|x)(?![\w%]))?(?![\w%])"
)
_SCALE = {
    "t": 1e12,
    "trillion": 1e12,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "m": 1e6,
    "million": 1e6,
    "k": 1e3,
    "thousand": 1e3,
}


@dataclass(frozen=True)
class Token:
    text: str
    value: float  # base units (USD, shares, pct points, x), sign dropped
    tol: float
    family: frozenset[str] | None  # units it may match; None = any


def tokens(text: str) -> list[Token]:
    """Figures written in a claim (see module docstring for what is skipped)."""
    clean = _NOT_FIGURES.sub(" ", _DATES.sub(" ", text))
    out = []
    for m in _TOKEN.finditer(clean):
        num, suf, cur = m["num"], (m["suf"] or ""), bool(m["cur"])
        raw = float(num.replace(",", ""))
        decimals = len(num.split(".")[1]) if "." in num else 0
        half = 0.5 * 10.0**-decimals
        key = suf.lower() if suf not in ("x", "%") else suf
        if key in _SCALE:
            scale, family = _SCALE[key], {"USD", "USD/share"} if cur else {"USD", "shares"}
        elif key == "%":
            scale, family = 1.0, {"pct"}
        elif key == "bps":
            scale, family = 0.01, {"pct"}
        elif key == "x":
            scale, family = 1.0, {"x"}
        elif cur:
            scale, family = 1.0, {"USD", "USD/share"}
        else:
            if "." not in num and "," not in num and (raw <= 12 or 1990 <= raw <= 2100):
                continue  # a count or a year
            scale, family = 1.0, None
        value = raw * scale
        out.append(
            Token(
                text=m.group(0).strip(),
                value=value,
                tol=max(half * scale, REL_TOL * value),
                family=frozenset(family) if family else None,
            )
        )
    return out


def _squash(text: str | None) -> str:
    return " ".join((text or "").split())


def supports(tok: Token, ev: Evidence) -> bool:
    if ev.kind in ("news", "filing_chunk", "gap"):
        return tok.text in _squash(f"{ev.label} {ev.text or ''}")
    if ev.value is None or not math.isfinite(ev.value):
        return False
    if tok.family is not None and ev.unit not in tok.family:
        return False
    return abs(abs(ev.value) - tok.value) <= tok.tol


# --------------------------------------------------------------------------- periods
def _labels_of(p: FiscalPeriod) -> set[tuple[int, str]]:
    """Stored fiscal labels that make up a period (Q4 = FY and Q3 YTD)."""
    if p.fiscal_period == "Q4":
        return {(p.fiscal_year, "FY"), (p.fiscal_year, "Q3")}
    return {(p.fiscal_year, p.fiscal_period)}


def allowed_labels(p: FiscalPeriod) -> set[tuple[int, str]]:
    """The requested period, its prior-year comparison and its TTM window (with the YTD
    inputs used to difference quarters)."""
    out = _labels_of(p) | _labels_of(p.year_earlier())
    for q in ttm_quarters(p):  # an FY's window is its own four quarters
        out |= _labels_of(q)
        if q.fiscal_period in ("Q2", "Q3"):
            out.add((q.fiscal_year, "Q1" if q.fiscal_period == "Q2" else "Q2"))
    return out


def period_problem(ev: Evidence, p: FiscalPeriod, allowed: set[tuple[int, str]]) -> str | None:
    if ev.kind == "xbrl_fact":
        label = (ev.meta.get("fiscal_year"), ev.meta.get("fiscal_period"))
        if label not in allowed:
            return f"{ev.id} is from {ev.period}, outside {p.label} and its comparisons"
    elif ev.kind == "computed" and ev.meta.get("anchor") not in (None, p.label):
        return f"{ev.id} was computed for {ev.meta.get('anchor')}, not {p.label}"
    return None


# --------------------------------------------------------------------------- checks
def check_claim(
    claim: Claim, by_id: dict[str, Evidence], p: FiscalPeriod, allowed: set[tuple[int, str]]
) -> list[tuple[str | None, str]]:
    """(token, reason) for each problem in one claim."""
    if not claim.evidence_ids:
        return [(None, "cites no evidence")]
    unknown = [i for i in claim.evidence_ids if i not in by_id]
    if unknown:
        return [(None, f"cites unknown evidence id(s) {', '.join(unknown)}")]
    cited = [by_id[i] for i in claim.evidence_ids]
    problems: list[tuple[str | None, str]] = []
    for ev in cited:
        why = period_problem(ev, p, allowed)
        if why:
            problems.append((None, why))
    for tok in tokens(claim.text):
        if not any(supports(tok, ev) for ev in cited):
            problems.append((tok.text, "number not found in the cited evidence"))
    phrase = advice_violation(claim.text, cited)
    if phrase:
        problems.append((phrase, "advice language"))
    return problems


def verify(memo: Memo, evidence: list[Evidence], period: object) -> VerifierReport:
    p = as_fiscal_period(period)
    assert p is not None
    by_id = {e.id: e for e in evidence}
    allowed = allowed_labels(p)
    failures: list[VerifierFailure] = []
    for i, line in enumerate(memo.key_metrics):
        loc = f"key_metrics[{i}]"
        ev = by_id.get(line.evidence_id)
        if ev is None:
            failures.append(VerifierFailure(location=loc, reason="unknown evidence id"))
        elif ev.display is None:
            failures.append(
                VerifierFailure(
                    location=loc,
                    token=line.display_value,
                    reason=f"{line.evidence_id} has no display figure, so it cannot be a key "
                    "metric; remove this line",
                )
            )
        elif line.display_value != ev.display:
            failures.append(
                VerifierFailure(
                    location=loc,
                    token=line.display_value,
                    reason=f"display_value must equal {line.evidence_id}'s display "
                    f"{ev.display!r} exactly",
                )
            )
        elif why := period_problem(ev, p, allowed):
            failures.append(VerifierFailure(location=loc, reason=why))
    for section in SECTIONS:
        for i, claim in enumerate(getattr(memo, section)):
            for token, reason in check_claim(claim, by_id, p, allowed):
                failures.append(
                    VerifierFailure(location=f"{section}[{i}]", token=token, reason=reason)
                )
    return VerifierReport(passed=not failures, failures=failures)


def remove_failing(memo: Memo, report: VerifierReport, gap_id: str) -> tuple[Memo, list[str]]:
    """Drop every failing claim / metric line; add one gap line citing `gap_id` if any claim
    was removed. Returns the new memo and the removed texts."""
    bad = {f.location for f in report.failures}
    removed: list[str] = []
    update: dict[str, list] = {}
    keep_metrics = []
    for i, line in enumerate(memo.key_metrics):
        if f"key_metrics[{i}]" in bad:
            removed.append(f"{line.name}: {line.display_value}")
        else:
            keep_metrics.append(line)
    update["key_metrics"] = keep_metrics
    for section in SECTIONS:
        kept = []
        for i, claim in enumerate(getattr(memo, section)):
            if f"{section}[{i}]" in bad:
                removed.append(claim.text)
            else:
                kept.append(claim)
        update[section] = kept
    if removed:
        update["contradictions_gaps"] = [
            *update["contradictions_gaps"],
            Claim(text=REMOVED_LINE, evidence_ids=[gap_id]),
        ]
    return memo.model_copy(update=update), removed


# --------------------------------------------------------------------------- staleness
def previous_trading_day(d: date) -> date:
    """Weekday before `d` (exchange holidays are not modelled)."""
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def cited_ids(memo: Memo) -> set[str]:
    """Evidence IDs the memo cites directly (key-metric lines and claims)."""
    cited = {line.evidence_id for line in memo.key_metrics}
    for section in SECTIONS:
        for claim in getattr(memo, section):
            cited.update(claim.evidence_ids)
    return cited


def cited_evidence(memo: Memo, evidence: list[Evidence]) -> list[Evidence]:
    """The items the memo cites, plus every computed item's inputs (transitively), so a reader
    can follow a formula to its sources. Keeps the evidence order; unknown IDs are ignored."""
    by_id = {e.id: e for e in evidence}
    keep: set[str] = set()
    todo = [i for i in cited_ids(memo) if i in by_id]
    while todo:
        i = todo.pop()
        if i in keep:
            continue
        keep.add(i)
        todo += [j for j in by_id[i].inputs if j in by_id and j not in keep]
    return [e for e in evidence if e.id in keep]


def stale_market(memo: Memo, evidence: list[Evidence], now: datetime) -> list[Evidence]:
    """Cited market items quoted before the previous trading day (ET)."""
    by_id = {e.id: e for e in evidence}
    cited = cited_ids(memo)
    cutoff = previous_trading_day(now.astimezone(ET).date())
    return [
        by_id[i]
        for i in sorted(cited, key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)
        if i in by_id
        and by_id[i].kind == "market"
        and by_id[i].value is not None
        and by_id[i].as_of.astimezone(ET).date() < cutoff
    ]
