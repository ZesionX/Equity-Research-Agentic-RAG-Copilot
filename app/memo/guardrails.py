"""Guardrails (SPEC.md, "Guardrails").

- Advice language in a claim fails verification unless a cited news item reports the same
  phrase (an analyst upgrade being reported, say).
- `ADVICE_NOTE` is prepended to the response when the user asked for advice.
- The disclaimer is added in `finalize`, never by the LLM; out-of-scope questions are refused
  by `plan` (both in `app/graph/nodes.py`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from app.memo.schema import Evidence

ADVICE_NOTE = "This tool does not give buy or sell advice. Here is the analysis instead."

ADVICE_RE = re.compile(
    r"\b((you|investors|we) (should|could) (buy|sell|hold)|(strong )?(buy|sell|hold) rating|"
    r"overweight|underweight|outperform|underperform|price target|target price|we recommend)\b",
    re.IGNORECASE,
)


def _squash(text: str | None) -> str:
    return " ".join((text or "").split()).lower()


def advice_violation(text: str, cited: Iterable[Evidence]) -> str | None:
    """The first advice phrase in `text` that no cited news item contains, else None."""
    news_text = [_squash(f"{e.label} {e.text or ''}") for e in cited if e.kind == "news"]
    for m in ADVICE_RE.finditer(" ".join(text.split())):
        phrase = m.group(0).lower()
        if not any(phrase in t for t in news_text):
            return m.group(0)
    return None
