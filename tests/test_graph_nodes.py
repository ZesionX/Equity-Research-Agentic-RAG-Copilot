"""Node logic without the graph: scope check, period resolution, grade checks, gaps, prompts."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from app.graph import nodes, periods
from app.llm.prompts import GRADER_TEXT_CHARS, grader_messages, planner_messages
from app.memo.schema import QueryPlan
from tests.graph_fakes import kb_ev, market_ev, news_ev, xbrl_ev


# --------------------------------------------------------------------------- scope check
def test_scope_keeps_universe_ticker_and_normalises():
    p = nodes.scope_check(
        QueryPlan(ticker=" $nvda ", tools=["news", "xbrl", "news"]), "NVDA growth?"
    )
    assert p.ticker == "NVDA" and p.refusal_reason is None
    assert p.tools == ["xbrl", "news"]


def test_scope_refuses_outside_universe():
    p = nodes.scope_check(QueryPlan(ticker="IBM"), "How is IBM doing?")
    assert p.refusal_reason and "IBM" in p.refusal_reason and "AAPL" in p.refusal_reason


def test_scope_maps_company_name_when_llm_ticker_is_wrong():
    p = nodes.scope_check(QueryPlan(ticker="GOOG"), "Is Alphabet's ad growth slowing?")
    assert p.ticker == "GOOGL" and p.refusal_reason is None


def test_scope_finds_ticker_when_llm_gave_none():
    p = nodes.scope_check(QueryPlan(ticker=None), "What did Costco say about margins?")
    assert p.ticker == "COST"


def test_scope_ticker_match_is_case_sensitive():
    # "cost" is a word, not Costco's ticker
    p = nodes.scope_check(QueryPlan(ticker=None), "what does it cost to borrow?")
    assert p.refusal_reason is not None


def test_scope_drops_invented_period():
    p = nodes.scope_check(
        QueryPlan(ticker="NVDA", fiscal_year=2025, fiscal_period="Q3"), "Is NVDA expensive?"
    )
    assert (p.fiscal_year, p.fiscal_period) == (None, None)
    assert any("does not name" in n for n in p.notes)


def test_scope_keeps_named_period_and_drops_invented_year():
    p = nodes.scope_check(
        QueryPlan(ticker="NVDA", fiscal_year=2026, fiscal_period="Q3"),
        "NVDA fiscal Q3 2026 margins",
    )
    assert (p.fiscal_year, p.fiscal_period) == (2026, "Q3")
    p = nodes.scope_check(
        QueryPlan(ticker="NVDA", fiscal_year=2026, fiscal_period="Q3"), "NVDA Q3 margins"
    )
    assert (p.fiscal_year, p.fiscal_period) == (None, "Q3")


def test_scope_year_alone_means_fy():
    p = nodes.scope_check(QueryPlan(ticker="AAPL", fiscal_year=2025), "Apple revenue in 2025")
    assert p.fiscal_period == "FY"


def test_scope_advice_detected_in_code():
    p = nodes.scope_check(QueryPlan(ticker="TSLA"), "Should I buy TSLA now?")
    assert p.advice_requested and nodes.ADVICE_NOTE in p.notes


def test_scope_adds_tools_the_metrics_need():
    p = nodes.scope_check(
        QueryPlan(ticker="NVDA", intent="risk_review", tools=["news"], metrics=["pe_ttm"]),
        "NVDA risks",
    )
    assert p.tools == ["filings_kb", "xbrl", "market", "news"]


def test_scope_empty_tools_means_all():
    p = nodes.scope_check(QueryPlan(ticker="NVDA"), "Tell me about NVDA")
    assert p.tools == ["filings_kb", "xbrl", "market", "news"]


# --------------------------------------------------------------------------- periods
@pytest.mark.parametrize(
    "fy,fp,question,label,accession",
    [
        (None, None, "NVDA risks", "FY2027 Q3", "Q-FY2027Q3"),
        (2026, "Q3", "NVDA fiscal Q3 2026", "FY2026 Q3", "Q-FY2026Q3"),
        (2026, "Q4", "NVDA FY2026 Q4", "FY2026 Q4", "K-FY2026"),
        (2026, "FY", "NVDA fiscal 2026", "FY2026", "K-FY2026"),
        (2025, "Q3", "NVDA Q3 2025", "FY2026 Q3", "Q-FY2026Q3"),  # calendar Jul-Sep 2025
        (2025, "Q4", "NVDA Q4 2025", "FY2026 Q4", "K-FY2026"),  # Oct-Dec 2025 -> ends Jan 25
        (2025, "FY", "NVDA in 2025", "FY2026", "K-FY2026"),  # calendar 2025 ~ FY2026
        (None, "Q3", "NVDA's latest Q3", "FY2027 Q3", "Q-FY2027Q3"),
    ],
)
def test_resolve(nvda_periods, fy, fp, question, label, accession):
    hit, notes = periods.resolve(nvda_periods, fy, fp, question)
    assert hit is not None and hit.label == label and hit.accession_no == accession
    assert notes and len(notes) == 1


def test_resolve_notes_say_calendar_or_fiscal(nvda_periods):
    _, notes = periods.resolve(nvda_periods, 2025, "Q3", "NVDA Q3 2025")
    assert "calendar" in notes[0]
    _, notes = periods.resolve(nvda_periods, 2026, "Q3", "fiscal Q3 2026")
    assert "fiscal labels" in notes[0]


def test_resolve_fiscal_year_in_progress_uses_latest_quarter(nvda_periods):
    hit, notes = periods.resolve(nvda_periods, 2027, "FY", "NVDA fiscal 2027")
    assert hit.label == "FY2027 Q3" and "no 10-K yet" in notes[0]


def test_resolve_outside_window_falls_back_to_latest(nvda_periods):
    hit, notes = periods.resolve(nvda_periods, 2019, "Q1", "NVDA Q1 2019")
    assert hit.label == "FY2027 Q3" and "not in the data window" in notes[0]


def test_resolve_no_rows():
    hit, notes = periods.resolve([], None, None)
    assert hit is None and notes


def test_resolved_period_shape(nvda_periods):
    hit, _ = periods.resolve(nvda_periods, 2026, "Q4", "FY2026 Q4")
    assert hit.resolved() == {
        "fiscal_year": 2026,
        "fiscal_period": "Q4",
        "period_end": "2026-01-25",
        "accession_no": "K-FY2026",
    }


def test_previous_quarter(nvda_periods):
    assert periods.previous_quarter(nvda_periods, "2025-10-26").label == "FY2026 Q2"
    assert periods.previous_quarter(nvda_periods, "2025-04-27").label == "FY2025 Q4"
    assert periods.previous_quarter(nvda_periods, "2025-01-26") is None


@pytest.mark.parametrize(
    "question,expected",
    [
        ("NVIDIA's gross margin in fiscal Q3 2026", (2026, "Q3")),
        ("Apple revenue in Q3 FY2026?", (2026, "Q3")),
        ("Apple revenue in Q3 FY26?", (2026, "Q3")),
        ("Tesla in 3Q 2026", (2026, "Q3")),
        ("MSFT third quarter of fiscal 2027", (2027, "Q3")),
        ("NVDA FY2026 Q4 results", (2026, "Q4")),
        ("NVDA fiscal 2026", (2026, "FY")),
        ("NVDA FY'25 revenue", (2025, "FY")),
        ("Alphabet's revenue in Q3 2026 and its YoY growth", (2026, "Q3")),
        ("NVDA Q3 2026 vs Q3 2025", None),  # a comparison: leave it to the planner
        ("NVDA risks", None),
        ("NVDA in 2025", None),  # bare calendar year: the planner decides
        ("NVDA's latest Q3", None),
        ("Item 1A of the 10-Q", None),
    ],
)
def test_explicit_period(question, expected):
    assert periods.explicit_period(question) == expected


def test_calendar_quarter_bounds():
    assert periods.calendar_quarter(2025, 4) == (date(2025, 10, 1), date(2025, 12, 31))
    assert periods.calendar_quarter(2024, 1) == (date(2024, 1, 1), date(2024, 3, 31))


# --------------------------------------------------------------------------- grade checks
P = {"fiscal_year": 2027, "fiscal_period": "Q3", "period_end": "2026-10-25", "accession_no": "x"}
Q4 = {"fiscal_year": 2026, "fiscal_period": "Q4", "period_end": "2026-01-25", "accession_no": "k"}


@pytest.mark.parametrize(
    "ev,period,ok",
    [
        (xbrl_ev(fy=2027, fp="Q3"), P, True),
        (xbrl_ev(fy=2026, fp="Q3", roles=("prior_year",)), P, True),
        (xbrl_ev(fy=2026, fp="Q3"), P, False),  # 'current' but wrong year
        (xbrl_ev(fy=2025, fp="Q1", roles=("ttm",)), P, True),
        (xbrl_ev(fy=2026, fp="FY", basis="fy"), Q4, True),  # Q4 = FY fact ...
        (xbrl_ev(fy=2026, fp="Q3", basis="ytd"), Q4, True),  # ... + Q3 YTD fact
        (xbrl_ev(fy=2026, fp="Q2"), Q4, False),
        (kb_ev(fy=2027, fp="Q3"), P, True),
        (kb_ev(fy=2027, fp="Q2"), P, False),
        (kb_ev(fy=2026, fp="FY", role="latest_10k_risk"), P, True),
        (kb_ev(fy=2026, fp="FY"), Q4, True),  # Q4 chunks live under the FY label
        (kb_ev(fy=2026, fp="FY", role="previous_period"), P, False),  # no retry period given
        (market_ev(), P, True),
    ],
)
def test_period_ok(ev, period, ok):
    assert nodes.period_ok(ev, period) is ok


def test_period_ok_previous_period_on_retry():
    prev = {"fiscal_year": 2027, "fiscal_period": "Q2", "period_end": "", "accession_no": None}
    assert nodes.period_ok(kb_ev(fy=2027, fp="Q2", role="previous_period"), P, prev)


def test_code_checks_drop_reasons():
    items = [
        xbrl_ev(1),
        xbrl_ev(2, ticker="AMD"),
        kb_ev(1, fy=2020),
        news_ev(1, when=datetime(2026, 12, 9, 20, tzinfo=UTC)),  # 3 pm ET on the filing day
        news_ev(2, when=datetime(2026, 12, 10, 14, tzinfo=UTC)),
    ]
    kept, dropped = nodes.code_checks(items, "NVDA", P, "2026-12-09", None)
    assert [e.id for e in kept] == ["xbrl-1", "news-2"]
    assert dropped == {"ticker": 1, "period": 1, "news_date": 1}


def test_missing_tools():
    plan = QueryPlan(
        ticker="NVDA",
        tools=["filings_kb", "xbrl", "market", "news"],
        metrics=["revenue", "net_cash"],
    )
    miss = nodes.missing_tools(plan, [xbrl_ev(metric="revenue"), market_ev()])
    assert set(miss) == {"filings_kb", "xbrl", "news"}
    assert "net_cash" in miss["xbrl"]


def test_missing_tools_ignores_not_meaningful_metrics():
    plan = QueryPlan(ticker="JPM", tools=["xbrl"], metrics=["gross_margin"])
    assert nodes.missing_tools(plan, []) == {}  # gross margin is not meaningful for a bank


# --------------------------------------------------------------------------- prompts
def test_planner_prompt_lists_universe_and_forbids_invented_periods():
    system, human = planner_messages("Is NVDA expensive?", today=date(2026, 12, 10))
    assert "2026-12-10" in system[1] and "NVDA: Nvidia" in system[1]
    assert "Never guess a period" in system[1] and human == ("human", "Is NVDA expensive?")


def test_grader_prompt_cuts_text():
    _, human = grader_messages("q", "NVDA", [("i1", "news", "x" * 1000)])
    assert "x" * GRADER_TEXT_CHARS in human[1] and "x" * (GRADER_TEXT_CHARS + 1) not in human[1]
