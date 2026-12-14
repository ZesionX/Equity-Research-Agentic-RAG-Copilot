"""Smoke: edgartools filings, section accessors (exact names), 8-K Ex-99.1, cover tags, company facts."""

from edgar import Company, set_identity

from app.core.config import get_settings

s = get_settings()
assert s.sec_identity_ok(), "Set SEC_IDENTITY in .env to 'Your Name you@email' first"
set_identity(s.SEC_IDENTITY)

co = Company("NVDA")
print("company:", co.name, "cik:", co.cik)
q = co.get_filings(form="10-Q").latest()
print("latest 10-Q:", q.accession_no, q.filing_date, q.url if hasattr(q, "url") else q.homepage_url)
tq = q.obj()
print("10-Q section keys:", list(tq.sections.keys()) if tq.sections else tq.items)
for key in ("Part I, Item 2", "Part II, Item 1A"):
    print(f"  {key}: {len(tq[key] or '')} chars")
# Cover-page dei tags (DocumentFiscalYearFocus/PeriodFocus, DocumentPeriodEndDate) live in entity_info.
ei = q.xbrl().entity_info
print(
    "cover tags: fiscal_year",
    ei["fiscal_year"],
    "fiscal_period",
    ei["fiscal_period"],
    "period_end",
    ei["document_period_end_date"],
)
assert ei["fiscal_year"] and ei["fiscal_period"] and ei["document_period_end_date"]
kf = co.get_filings(form="10-K").latest()
print("10-K cover fiscal_period:", kf.xbrl().entity_info["fiscal_period"])
k = kf.obj()
print("10-K items:", k.items, "| Item 1A chars:", len(k["Item 1A"] or ""))
ek = next(f for f in co.get_filings(form="8-K").head(20) if "2.02" in str(f.obj().items))
print("8-K 2.02:", ek.accession_no, "attachments:", [a.document_type for a in ek.attachments][:8])
facts = co.get_facts()
print("company facts loaded:", type(facts).__name__)
