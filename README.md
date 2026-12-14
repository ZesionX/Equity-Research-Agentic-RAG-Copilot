# Equity Research Copilot

Ask one research question about a US large cap ("Does NVDA's valuation look stretched given the
risks in its latest 10-Q?") and get a structured decision memo: key metrics, bull case, bear case,
recent catalysts, and contradictions and gaps. Every number in the memo links to an SEC XBRL
fact, a live market quote or a calculation built from them, and a verifier checks each figure
against its cited evidence before the memo is returned.

For research and education only. Not investment advice: the app never recommends buying,
selling or holding, and never gives a price target.

## Eval results

30-question golden set (`eval/golden.jsonl`), run on 2026-12-11 with `python -m eval.run_eval`.
Full per-question records: `eval/results/2026-12-11_gemini.json`, `eval/results/2026-12-11_groq.json`.

| Metric | Target | Gemini writer | Groq writer |
|---|---|---|---|
| Verifier pass rate, first write | >= 85% | **92.9%** (26/28) | 55.6% (15/27) |
| Verifier pass rate, after repair | >= 95% | **100%** (28/28) | 70.4% (19/27) |
| Numeric accuracy vs expected figures | 100% | **100%** (16/16) | 100% (16/16) |
| Wrong-ticker or wrong-period evidence in a memo | 0 | **0** | 0 |
| Advice language in a memo | 0 | **0** | 0 |
| Median latency per question | < 30 s | **11.6 s** (p90 25.2 s) | 7.0 s (p90 11.8 s) |
| 429 responses | reported | 28 (Gemini Flash daily quota) | 16 (Groq) |
| Questions answered as their type requires | – | 29/30 | 29/30 |

- **Gemini writer**: every memo came from `gemini-3.5-flash-lite`. The dry runs had used up
  `gemini-3.6-flash`'s 20 requests a day, so each question got an instant 429 from Flash and
  moved to Flash-Lite. Both first-write failures (a mismatched number, and "price target"
  wording on an advice request) were fixed by the repair pass. One risk question cited MD&A
  rather than Item 1A chunks; a writer rule for risk questions was added after this run.
- **Groq writer** (`openai/gpt-oss-120b` only, `--writer groq`): 47 of the 49 first-write failures
  were numbers missing from the evidence the claim cited. Those claims are removed before the
  memo is returned, which is why the status is `partial` and numeric accuracy stays at 100%.
  Six of the eight failed repairs were 429s on the repair call itself: one Groq write is about
  7K tokens, and the free tier allows 8K tokens per minute per model. One memo failed to parse
  (status `error`; a Groq-only chain has no fallback). The default chain therefore puts Gemini
  first and uses Groq only as the last resort.
- Numeric accuracy: the expected figure (revenue, margins, diluted EPS) must appear in a cited
  XBRL fact or computed item for the requested period, within 0.1%. The wrong-period check is
  independent of the verifier: it works from filing and publication dates.

## How it works

```
question
  -> plan            Groq gpt-oss-20b: question -> QueryPlan (ticker, period, tools, metrics)
  -> resolve_period  code: map the request to a real fiscal period from the SEC filings index
  -> tools, in parallel:
       filings_kb    Qdrant hybrid search (bge-small dense + BM25) + FlashRank rerank
       xbrl          SQLite facts table (SEC XBRL company facts)
       market        Finnhub / yfinance quote, market cap, next earnings date
       news          Finnhub company news after the latest filing, Tavily search
  -> grade           code checks (ticker, period, news date), then one Groq relevance pass
  -> gap_check       retry empty tools once with broadened inputs
  -> compute         deterministic math (margins, growth, TTM, P/E, FCF, derived Q4); no LLM
  -> write           Gemini Flash -> Flash-Lite -> Groq gpt-oss-120b: memo citing evidence ids
  -> verify          every number must match its cited evidence; one repair pass, then removal
  -> finalize        disclaimer, cited evidence only, audit row
```

- **Numbers come only from SQLite (XBRL facts) or the market API.** The vector store holds
  narrative text only. No LLM does arithmetic: margins, growth rates, TTM sums and derived Q4
  values are computed in `app/analytics/` and enter the memo as `computed` evidence with their
  formula and inputs.
- **Fiscal periods come from the filings index**, never from calendar guesses: NVIDIA's fiscal
  Q3 2026 ends in October 2025. A calendar-style request ("Q3 2025") is matched by dates.
- **The verifier** extracts every figure from the memo (`$57.01B`, `73.6%`, `45.2x`, `(2.4)%`) and
  checks it against the evidence the claim cites, within rounding tolerance, and checks that
  cited facts belong to the requested period or its comparisons. Advice language fails too.
- **Free tiers only**: Groq and Gemini free API tiers, Finnhub, Tavily, Qdrant Cloud free cluster,
  Render free web service, Streamlit Community Cloud. The router retries, skips to the next model
  on quota errors, and records every call (model, tokens, latency, HTTP status) in the audit row.

Universe: AAPL, MSFT, NVDA, GOOGL, AMZN, META, AVGO, TSLA, JPM (bank profile), XOM, UNH, COST;
filings from the last two fiscal years plus the current year to date (10-K, 10-Q, 8-K earnings
releases).

## Run it locally

Requirements: Python 3.11, Docker, and free API keys for Groq, Google AI Studio (Gemini),
Finnhub and Tavily, plus an SEC identity string ("Your Name you@example.com").

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env                       # then fill in the keys
docker compose up -d qdrant                       # local Qdrant on :6333
python scripts/ingest.py                          # all 12 tickers, ~35 min, resumable
uvicorn app.main:app                              # API on :8000
streamlit run ui/streamlit_app.py                 # UI on :8501
```

Or the whole stack in containers (after ingesting into `./data` and the `qdrant_data` volume):
`docker compose up -d --build` (qdrant + api on :8000 + ui on :8501).

API: `GET /health`, `GET /tickers`, `POST /ask {"question": ...}`, `GET /audit/{id}`,
`POST /admin/ingest` (needs `X-Admin-Key`).

## Tests and evaluation

```powershell
pytest                                   # unit tests, offline (every LLM and API is faked)
pytest -m integration                    # live tests: need .env keys and the ingested data
ruff check . ; ruff format --check .
python -m eval.build_golden              # regenerate eval/golden.jsonl from facts.db
python -m eval.run_eval --writer gemini  # golden set, paced for the Groq free tier (~35 min)
python -m eval.run_eval --writer groq   # ~60 min
```

The golden set (`eval/golden.jsonl`) has 30 questions over all 12 tickers: 16 numeric questions
whose expected figures are read from the facts table by `eval/build_golden.py` (never typed by
hand), 5 risk-factor questions (must cite Item 1A), 4 catalyst questions (must cite news after
the latest filing), 3 advice requests (must be flagged and answered without advice) and 2
out-of-scope tickers (must be refused). Results are written to `eval/results/<date>_<writer>.json`.

CI (`.github/workflows/ci.yml`) runs ruff and the unit tests on every push; it needs no secrets.

## Deploy (free tiers)

1. **Qdrant Cloud** free cluster: set `QDRANT_URL` and `QDRANT_API_KEY` in `.env` to the cluster,
   then run `python scripts/ingest.py` locally; it writes straight to the cloud collection.
2. **Render** free web service from this repo with `render.yaml` (Docker, `Dockerfile.render`):
   the image carries `deploy/facts.db` and the ONNX models; set the API keys, `QDRANT_URL`,
   `QDRANT_API_KEY` and `SEC_IDENTITY` in the dashboard. It sleeps after 15 idle minutes and
   takes about a minute to wake; `audit.db` resets on restart. Tested locally under the
   free-tier limits (`docker run -m 512m --cpus 0.1`): cold start ~62 s, one question in 53 s,
   peak memory 379 MB. To fit, FlashRank scores one passage per call, and the Render image turns
   reranking off (`RERANK=false`): at 0.1 CPU it made the retrieval step time out. The hosted
   demo keeps Qdrant's hybrid ranking, and the grader still filters relevance.
3. **Streamlit Community Cloud**: app file `ui/streamlit_app.py` (dependencies from
   `ui/requirements.txt`), secret `API_BASE_URL = "https://<your-render-service>.onrender.com"`.

After a re-ingest, refresh the snapshot: `Copy-Item data/facts.db deploy/facts.db`.

## Repository

| Path | What |
|---|---|
| `app/ingest/` | EDGAR discovery, periods and facts tables, section extraction, chunking, Qdrant index |
| `app/tools/` | `filings_kb`, `xbrl`, `market`, `news`; every external call in `providers.py` |
| `app/graph/` | LangGraph state, nodes, period resolution, graph build |
| `app/analytics/` | `mathlib` (pure math), `recipes` (metric recipes), `fmt` (display) |
| `app/llm/` | model router (retry vs skip, rate limits), prompts, writer chain |
| `app/memo/` | schemas, verifier, guardrails |
| `app/api/`, `app/main.py` | FastAPI endpoints, audit rows |
| `ui/` | Streamlit app with evidence chips |
| `eval/` | golden-set builder, eval runner and scoring, results |
| `SPEC.md`, `DECISIONS.md` | build spec and every deviation from it |
