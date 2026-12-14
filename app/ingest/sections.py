"""Narrative section extraction, cleaning and chunking (SPEC.md, ingestion steps 4 and 5).

Figures come from the facts table, so tables where most cells are numbers are dropped here;
short text tables are kept as compact Markdown.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)

# (edgartools section key, section code, title, plain-text fallback accessor)
SECTIONS: dict[str, list[tuple[str, str, str, str]]] = {
    "10-K": [
        ("part_i_item_1", "Item 1", "Business", "Item 1"),
        ("part_i_item_1a", "Item 1A", "Risk Factors", "Item 1A"),
        ("part_ii_item_7", "Item 7", "MD&A", "Item 7"),
        ("part_ii_item_7a", "Item 7A", "Market Risk", "Item 7A"),
    ],
    "10-Q": [
        ("part_i_item_2", "Item 2", "MD&A", "Part I, Item 2"),
        ("part_ii_item_1a", "Item 1A", "Risk Factors", "Part II, Item 1A"),
    ],
}
EX991 = ("EX-99.1", "Earnings Release")
SECTION_CODES = sorted({c for v in SECTIONS.values() for _, c, _, _ in v} | {EX991[0]})

MAX_TOKENS = 450  # chunk body, overlap included
OVERLAP_TOKENS = 50
MAX_TEXT_TABLE_ROWS = 30
MIN_SECTION_CHARS = 200


# --------------------------------------------------------------------------- tokenizer


class TokenCounter(Protocol):
    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character (start, end) of each token, no special tokens, no truncation."""


class WordTokenizer:
    """Whitespace/punctuation tokenizer; used in tests and as a fallback."""

    _rx = re.compile(r"\w+|[^\w\s]")

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in self._rx.finditer(text)]


class HFTokenizer:
    """The dense model's own WordPiece tokenizer, so chunk sizes match what bge-small sees."""

    def __init__(self, tokenizer_json: Path):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json))
        self.tok.no_truncation()
        self.tok.no_padding()

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return list(self.tok.encode(text, add_special_tokens=False).offsets)


def find_tokenizer_json(models_dir: Path, model_name: str) -> Path | None:
    """Locate tokenizer.json for a FastEmbed model in its cache dir (e.g. BAAI/bge-small...)."""
    stem = model_name.split("/")[-1]
    hits = sorted(models_dir.glob(f"*{stem}*/**/tokenizer.json"))
    return hits[0] if hits else None


# --------------------------------------------------------------------------- cleaning

_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|$%&~<>'\"])")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_SYMBOL_ONLY = re.compile(r"^[\s$%()€£]*$")
_NUMERIC = re.compile(
    r"^[(\-–—+]?\s*[$€£]?\s*\(?\d[\d,]*(\.\d+)?\)?\s*(%|x|pts|bps|pp)?\s*\)?$|^[—–-]+$",
    re.IGNORECASE,
)


def _unescape(text: str) -> str:
    return _MD_ESCAPE.sub(r"\1", _MD_LINK.sub(r"\1", text))


def _split_row(line: str) -> list[str]:
    # Split on unescaped pipes only, then unescape each cell.
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [_unescape(c).strip() for c in re.split(r"(?<!\\)\|", body)]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells if c)


def numeric_share(rows: list[list[str]]) -> float:
    """Share of non-empty cells that are numbers ($ and % fragments count as empty).

    A row's first cell is its label ("Revenue") and is not scored; header rows (empty first
    cell) are scored with colspan repeats removed, so a spanned header counts once.
    """
    num = total = 0
    for row in rows:
        cells = _dedupe(row[1:]) if row and row[0] else _dedupe(row)
        for c in cells:
            if _SYMBOL_ONLY.match(c):
                continue
            total += 1
            num += bool(_NUMERIC.match(c))
    return num / total if total else 0.0


def _dedupe(cells: list[str]) -> list[str]:
    """Drop empty cells and colspan repeats (edgartools repeats a spanned header per column)."""
    out: list[str] = []
    for c in cells:
        if c and (not out or out[-1] != c):
            out.append(c)
    return out


def render_table(lines: list[str]) -> str | None:
    """Compact Markdown for a text table, or None if it should be dropped."""
    rows = [r for r in (_split_row(ln) for ln in lines) if not _is_separator(r)]
    rows = [r for r in rows if any(c for c in r)]
    if not rows or numeric_share(rows) > 0.5:
        return None
    rows = [_dedupe(r) for r in rows]
    rows = [r for r in rows if r]
    if len(rows) > MAX_TEXT_TABLE_ROWS:
        return None
    if all(len(r) == 1 for r in rows):  # layout table (bullets, callouts): plain text
        return "\n".join(r[0] for r in rows)
    return "\n".join("| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in rows)


def clean_markdown(md: str) -> str:
    """Drop numeric tables, keep text tables compact, unescape Markdown, normalise blank lines."""
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            table = render_table(lines[i:j])
            if table:
                out.extend(["", table, ""])
            i = j
            continue
        out.append(_unescape(lines[i]).rstrip())
        i += 1
    text = "\n".join(out)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- chunking

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[\"“(\[A-Z0-9•])")


def _units(text: str, tok: TokenCounter, max_unit: int) -> list[str]:
    """Paragraphs; a paragraph over max_unit tokens becomes sentences; a sentence still over
    the limit is cut on token boundaries."""
    out: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(tok.offsets(para)) <= max_unit:
            out.append(para)
            continue
        for sent in _SENT_SPLIT.split(para):
            offs = tok.offsets(sent)
            if len(offs) <= max_unit:
                out.append(sent)
                continue
            for k in range(0, len(offs), max_unit):
                window = offs[k : k + max_unit]
                out.append(sent[window[0][0] : window[-1][1]])
    return out


def _tail(text: str, tok: TokenCounter, n: int) -> str:
    """Last ~n tokens of text, starting on a word boundary."""
    offs = tok.offsets(text)
    if len(offs) <= n:
        return text
    start = offs[-n][0]
    if start > 0 and not text[start - 1].isspace():
        nxt = text.find(" ", start)
        start = nxt + 1 if nxt != -1 else start
    return text[start:].strip()


def chunk_text(
    text: str,
    tok: TokenCounter,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> list[str]:
    """Greedy paragraph packing into chunks of at most max_tokens (overlap included); each
    chunk after the first starts with the last ~overlap tokens of the previous one."""
    units = _units(text, tok, max_tokens - overlap)
    chunks: list[str] = []
    cur: list[str] = []
    cur_n = 0
    for u in units:
        n = len(tok.offsets(u))
        if cur and cur_n + n > max_tokens:
            body = "\n\n".join(cur)
            chunks.append(body)
            tail = _tail(body, tok, overlap)
            cur, cur_n = [tail], len(tok.offsets(tail))
        cur.append(u)
        cur_n += n
    if cur and (not chunks or cur_n > len(tok.offsets(cur[0]))):
        chunks.append("\n\n".join(cur))
    return chunks


# --------------------------------------------------------------------------- filings -> chunks


@dataclass
class Section:
    code: str  # "Item 1A", "EX-99.1"
    title: str  # "Risk Factors"
    text: str  # cleaned


@dataclass
class Chunk:
    id: str
    text: str
    payload: dict[str, Any]


def base_form(form: str) -> str:
    return form.removesuffix("/A")


def extract_sections(obj: Any, form: str) -> tuple[list[Section], list[str]]:
    """Cleaned narrative sections of a parsed 10-K/10-Q. Returns (sections, notes)."""
    out: list[Section] = []
    notes: list[str] = []
    secs = getattr(obj, "sections", None) or {}
    for key, code, title, fallback in SECTIONS.get(base_form(form), []):
        md = None
        try:
            if key in secs:
                md = secs[key].markdown()
        except Exception as e:  # edgartools section parse failure: try plain text
            notes.append(f"{code}: markdown failed ({type(e).__name__})")
        if not md:
            try:
                md = obj[fallback]
                if md:
                    notes.append(f"{code}: plain-text fallback (tables not filtered)")
            except Exception:
                md = None
        text = clean_markdown(md) if md else ""
        if len(text) < MIN_SECTION_CHARS:
            notes.append(f"{code}: missing or too short ({len(text)} chars)")
            continue
        out.append(Section(code, title, text))
    return out, notes


def extract_ex991(filing: Any) -> tuple[list[Section], list[str]]:
    """Exhibit 99.1 (earnings press release) of an 8-K Item 2.02."""
    for att in getattr(filing, "attachments", []) or []:
        if (att.document_type or "").upper() == EX991[0]:
            md = att.markdown() if hasattr(att, "markdown") else att.text()
            text = clean_markdown(md or "")
            if len(text) >= MIN_SECTION_CHARS:
                return [Section(EX991[0], EX991[1], text)], []
            return [], [f"EX-99.1 too short ({len(text)} chars)"]
    return [], ["no EX-99.1 attachment"]


def header(ticker: str, form: str, label: str, code: str, title: str) -> str:
    return f"[{ticker} | {form} | {label} | {code} {title}]"


def point_id(accession_no: str, section: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{accession_no}:{section}:{chunk_index}"))


def build_chunks(
    sections: Sequence[Section],
    *,
    ticker: str,
    cik: str,
    form: str,
    fiscal_year: int,
    fiscal_period: str,
    filed_date: str,
    accession_no: str,
    url: str,
    tok: TokenCounter,
) -> list[Chunk]:
    """Chunks with context headers and the SPEC payload; chunk_index runs per section."""
    label = f"FY{fiscal_year}" if fiscal_period == "FY" else f"FY{fiscal_year} {fiscal_period}"
    out: list[Chunk] = []
    for sec in sections:
        head = header(ticker, form, label, sec.code, sec.title)
        for i, body in enumerate(chunk_text(sec.text, tok)):
            text = f"{head} {body}"
            out.append(
                Chunk(
                    id=point_id(accession_no, sec.code, i),
                    text=text,
                    payload={
                        "ticker": ticker,
                        "cik": cik,
                        "form_type": form,
                        "fiscal_year": fiscal_year,
                        "fiscal_period": fiscal_period,
                        "section": sec.code,
                        "section_title": sec.title,
                        "filed_date": filed_date,
                        "accession_no": accession_no,
                        "source_url": url,
                        "chunk_index": i,
                        "text": text,
                    },
                )
            )
    return out
