"""Metric -> concept resolution through metrics.yaml profiles (bank profile for JPM)."""

from app.core.config import load_universe, metric_concepts, not_meaningful


def test_standard_revenue_fallbacks_in_order():
    assert metric_concepts("revenue")[:2] == [
        "us-gaap:Revenues",
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
    ]


def test_bank_profile_overrides_revenue_and_keeps_other_metrics():
    assert load_universe()["JPM"] == "bank"
    assert metric_concepts("revenue", "bank")[0] == "us-gaap:RevenuesNetOfInterestExpense"
    assert metric_concepts("net_income", "bank") == metric_concepts("net_income")
    assert metric_concepts("net_interest_income", "bank") == ["us-gaap:InterestIncomeExpenseNet"]
    assert metric_concepts("net_interest_income") == []


def test_bank_not_meaningful_metrics():
    assert {"gross_margin", "operating_margin", "net_cash"} <= not_meaningful("bank")
    assert not_meaningful("standard") == set()
