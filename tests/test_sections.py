"""Section cleaning (numeric tables dropped, text tables kept) and chunking."""

from app.ingest.sections import (
    Section,
    WordTokenizer,
    build_chunks,
    chunk_text,
    clean_markdown,
    header,
    numeric_share,
    point_id,
)

NUMERIC_TABLE = """Summary

| | Three Months Ended Oct 25, 2026 | Three Months Ended Oct 25, 2026 | Year-over-Year Change |
| --- | --- | --- | --- |
| | ($ in millions) | | |
| Revenue | $ | 115,844 | 103 | % |
| Gross margin | 74.8 | % | 1.4 pts |
| Net income | $ | 65,287 | (2.4) | % |

We specialize in accelerated computing\\. Revenue rose\\."""

TEXT_TABLE = """| Name | Role |
| --- | --- |
| Jensen Huang | President and Chief Executive Officer |
| Colette Kress | Executive Vice President and Chief Financial Officer |"""


def test_numeric_table_dropped_and_text_unescaped():
    out = clean_markdown(NUMERIC_TABLE)
    assert "115,844" not in out and "|" not in out
    assert "We specialize in accelerated computing. Revenue rose." in out


def test_text_table_kept_as_compact_markdown():
    out = clean_markdown(TEXT_TABLE)
    assert "| Jensen Huang | President and Chief Executive Officer |" in out
    assert "---" not in out


def test_numeric_share_ignores_labels_and_symbol_cells():
    assert numeric_share([["Revenue", "$", "115,844", "", "%", "grew"]]) == 0.5
    assert numeric_share([["Margin", "—", "(2.4)", "-0.2 pts", "45.2x"]]) == 1.0
    # header row: empty label cell, spanned header counted once
    assert numeric_share([["", "Three Months", "Three Months"], ["Revenue", "1", "2"]]) == 2 / 3


def test_colspan_header_deduped_in_text_table():
    md = "| | Plan A | Plan A | Plan B |\n| --- | --- | --- | --- |\n| Goal | grow | grow | hold |"
    assert clean_markdown(md).splitlines()[0] == "| Plan A | Plan B |"


def _para(i: int, words: int) -> str:
    return " ".join(f"w{i}x{k}" for k in range(words)) + "."


def test_chunks_respect_max_tokens_and_overlap():
    tok = WordTokenizer()
    text = "\n\n".join(_para(i, 120) for i in range(12))
    chunks = chunk_text(text, tok, max_tokens=450, overlap=50)
    assert len(chunks) > 2
    for c in chunks:
        assert len(tok.offsets(c)) <= 450
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.split()[0] in a.split()  # next chunk starts inside the previous one's tail


def test_long_paragraph_is_split():
    tok = WordTokenizer()
    one = " ".join(f"word{k}" for k in range(2000))  # no sentence breaks at all
    chunks = chunk_text(one, tok, max_tokens=450, overlap=50)
    assert all(len(tok.offsets(c)) <= 450 for c in chunks)
    assert "word1999" in chunks[-1]


def test_short_text_is_one_chunk():
    assert chunk_text("Just one paragraph.", WordTokenizer()) == ["Just one paragraph."]


def test_build_chunks_header_payload_and_ids():
    secs = [Section("Item 1A", "Risk Factors", "Export controls may limit sales.")]
    kw = dict(
        ticker="NVDA",
        cik="0001045810",
        form="10-Q",
        fiscal_year=2026,
        fiscal_period="Q3",
        filed_date="2025-11-19",
        accession_no="0001045810-25-000230",
        url="https://x",
        tok=WordTokenizer(),
    )
    (c,) = build_chunks(secs, **kw)
    assert c.text.startswith("[NVDA | 10-Q | FY2026 Q3 | Item 1A Risk Factors] Export")
    assert c.payload["section"] == "Item 1A" and c.payload["fiscal_year"] == 2026
    assert c.payload["text"] == c.text and c.payload["chunk_index"] == 0
    assert c.id == point_id("0001045810-25-000230", "Item 1A", 0) == build_chunks(secs, **kw)[0].id
    assert (
        header("NVDA", "10-K", "FY2026", "Item 7", "MD&A") == "[NVDA | 10-K | FY2026 | Item 7 MD&A]"
    )
