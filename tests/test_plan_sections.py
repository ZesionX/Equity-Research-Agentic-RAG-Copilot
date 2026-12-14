"""QueryPlan.kb_sections only holds payload section codes (DECISIONS.md M2)."""

from typing import get_args

from app.ingest.sections import SECTION_CODES
from app.memo.schema import QueryPlan, SectionCode


def test_section_literal_matches_ingestion_codes():
    assert sorted(get_args(SectionCode)) == sorted(SECTION_CODES)


def test_codes_pass_through_case_insensitively():
    assert QueryPlan(kb_sections=["Item 1A", "item 7", "ex-99.1"]).kb_sections == [
        "Item 1A",
        "Item 7",
        "EX-99.1",
    ]


def test_names_map_to_codes_and_unknowns_are_dropped():
    plan = QueryPlan(
        kb_sections=["Risk Factors", "Management’s Discussion and Analysis", "Notes", "MD&A"]
    )
    assert plan.kb_sections == ["Item 1A", "Item 7", "Item 2"]


def test_part_prefix_is_ignored():
    assert QueryPlan(kb_sections=["Part II, Item 1A"]).kb_sections == ["Item 1A"]


def test_json_schema_offers_only_codes():
    schema = QueryPlan.model_json_schema()
    items = schema["properties"]["kb_sections"]["items"]
    assert sorted(items["enum"]) == sorted(SECTION_CODES)
