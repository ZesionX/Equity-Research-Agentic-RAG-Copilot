"""`config.writer_chain`: the eval's `--writer gemini|groq` option."""

from __future__ import annotations

import pytest

from app.core.config import WRITER_CHAIN, writer_chain


def test_gemini_and_default_are_the_full_chain():
    assert writer_chain(None) is WRITER_CHAIN
    assert writer_chain("gemini") is WRITER_CHAIN


def test_groq_is_only_the_groq_step_and_not_partial():
    chain = writer_chain("groq")
    assert [s["provider"] for s in chain] == ["groq"]
    assert chain[0]["marks_partial"] is False
    assert WRITER_CHAIN[-1]["marks_partial"] is True  # the shared chain is untouched


def test_unknown_writer_is_rejected():
    with pytest.raises(ValueError):
        writer_chain("openai")
