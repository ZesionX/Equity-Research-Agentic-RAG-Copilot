from datetime import date

import pytest

from app.ingest.facts import PeriodRow


def _p(acc, form, fy, fp, end, filed):
    return PeriodRow(acc, "NVDA", "0001045810", form, fy, fp, end, filed, f"https://sec/{acc}")


@pytest.fixture
def nvda_periods() -> list[PeriodRow]:
    """NVDA-shaped calendar: fiscal year ends late January (FY2026 ends 2026-01-25)."""
    return [
        _p("K-FY2025", "10-K", 2025, "FY", date(2025, 1, 26), date(2025, 2, 26)),
        _p("Q-FY2026Q1", "10-Q", 2026, "Q1", date(2025, 4, 27), date(2025, 5, 28)),
        _p("Q-FY2026Q2", "10-Q", 2026, "Q2", date(2025, 7, 27), date(2025, 8, 27)),
        _p("Q-FY2026Q3", "10-Q", 2026, "Q3", date(2025, 10, 26), date(2025, 11, 19)),
        _p("K-FY2026", "10-K", 2026, "FY", date(2026, 1, 25), date(2026, 2, 25)),
        _p("Q-FY2027Q3", "10-Q", 2027, "Q3", date(2026, 10, 25), date(2026, 12, 9)),
        _p("8K-Q3", "8-K", None, None, None, date(2026, 11, 17)),
    ]


def fact(concept, start, end, value, form, acc, filed, unit="USD", fy=None, fp=None):
    """A company-facts record; fy/fp are the *filing's* labels and must be ignored."""
    return {
        "concept": concept,
        "unit": unit,
        "period_start": start,
        "period_end": end,
        "numeric_value": value,
        "form_type": form,
        "accession": acc,
        "filing_date": filed,
        "fiscal_year": fy,
        "fiscal_period": fp,
    }


@pytest.fixture(autouse=True)
def _no_live_llm(request, monkeypatch):
    """Unit tests must never reach a real LLM (free-tier quotas are tiny): building a client
    raises. Integration tests are exempt."""
    if request.node.get_closest_marker("integration") or request.node.get_closest_marker(
        "builds_llm_clients"
    ):
        return
    import langchain.chat_models

    def refuse(*_a, **_k):
        raise RuntimeError("unit test tried to build a real LLM client; fake it")

    monkeypatch.setattr(langchain.chat_models, "init_chat_model", refuse)
