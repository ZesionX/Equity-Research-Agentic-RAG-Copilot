# Equity Research Copilot

**Read `SPEC.md` first.** It is the source of truth: hard rules, milestones (M0–M6) and acceptance checks.
Log every deviation from the spec as one line in `DECISIONS.md`.

## Run commands (Windows PowerShell, from the repo root)

```powershell
.\.venv\Scripts\Activate.ps1                     # activate the venv (Python 3.11)
docker compose up -d qdrant                      # local Qdrant on :6333
python -m scripts.smoke.smoke_fastembed          # any smoke script: python -m scripts.smoke.<name>
python scripts/ingest.py --tickers NVDA AAPL     # offline ingestion (M1+)
uvicorn app.main:app --reload                    # API on :8000 (M5+)
streamlit run ui/streamlit_app.py                # UI on :8501 (M5+)
docker compose up -d --build                     # whole stack in containers: qdrant + api + ui
pytest                                           # unit tests (integration excluded by default)
pytest -m integration                            # integration tests (need .env keys)
ruff check . ; ruff format --check .             # lint + format check
```

Secrets live in `.env` (copy from `.env.example`); never commit it, never print key values.

## Progress

Keep this section current: it is the hand-off between sessions. Last updated 2026-12-11, M6 in progress (WIP commit).

### Current state (read this first)

- Milestones M0-M5 are DONE and committed on `main` (not pushed; no remote configured). **M6 eval and
  deploy is IN PROGRESS**: see the M6 section below for what is done and the exact next steps.
- Latest commit is "M6 WIP 4: eval results in README". Only the deploy (needs the user) is left. Run `git status` / `git log --oneline` to confirm.
- Local data is NOT in git: `data/facts.db` (SQLite: periods, facts, ingest_log), `data/cache/`
  (edgartools HTTP cache, FastEmbed/FlashRank models) and the Qdrant collection `filings_v1` in the
  Docker volume `qdrant_data` (`docker compose down -v` deletes it). On a fresh machine or after a wipe:
  `docker compose up -d qdrant`, then `python scripts/ingest.py` (all 12 tickers, ~35 min; resumable,
  re-runs skip finished filings). Sanity check: `pytest -m integration` (24 tests: M1 ingestion, M2 tools,
  M3/M4 live graph, M5 API; the graph/API tests spend ~7 Groq calls and 1-2 Gemini writer calls, mind the
  8K TPM).
- Quick health check at session start: `docker compose ps` (qdrant running), `pytest` (353 pass),
  `ruff check . ; ruff format --check .`.

### Reusable building blocks (don't rewrite these)

- `app/core/config.py`: `get_settings()`, `load_universe()` (ticker -> profile), `load_company_names()`,
  `load_metrics_config()`, `metric_concepts(metric, profile)`, `not_meaningful(profile)`, LLM_ROLES /
  LLM_FALLBACKS / WRITER_CHAIN / RATE_LIMITS / DAILY_REQUEST_LIMITS.
- `app/core/db.py`: `connect(path, read_only=True)` for runtime reads of facts.db; `init_audit_db()` creates
  `market_cache` + `audit` in audit.db (market cache in use since M2; `audit` is M5's).
- `app/ingest/facts.py`: `load_periods(conn, ticker)` -> `PeriodRow` list, `PeriodIndex`, `PeriodRow.label`
  ("FY2026 Q3").
- `app/ingest/index.py`: `get_client()`, `Embedder` (`.dense.query_embed`, `.sparse.query_embed`).
  `app/ingest/sections.py`: `SECTION_CODES`. Hybrid query example: `tests/integration/test_ingestion.py`.
- `scripts/smoke/*`: verified call shapes for Finnhub, yfinance, Tavily, FlashRank, Groq, Gemini
  (`_llm_common.py`: `init_chat_model(..., api_key=...)` + `with_structured_output(method=...)`).
- M2 tools (`app/tools/`): `xbrl.get_facts(plan, period)`, `filings_kb.search(plan, period)`,
  `market.get_snapshot(ticker)`, `news.get_news(plan, since)`; all return `list[Evidence]` with temp IDs
  (`xbrl-N`, `kb-N`, `mkt-N`, `news-N`) and raise `common.ToolError` on failure. `common.latest_filed(conn,
  ticker)` is the news cut-off (resolve_period's `latest_filed`); `common.as_fiscal_period()` accepts a
  ResolvedPeriod dict / PeriodRow / None. External calls: `app/tools/providers.py`. `app/analytics/fmt.py`
  `fmt(value, unit)` is the only display formatter.
- M3 graph/LLM (`app/graph/`, `app/llm/`): `nodes.traced(name)` decorator (a node returns its trace note
  in `_note`), `nodes.run_tool()`, `nodes.evidence_key()`, `nodes.missing_tools()`, `nodes.DISCLAIMER`,
  `periods.resolve()` / `previous_quarter()`, `router.classify()` / `build_structured()` / `get_llm()`.
  Test fakes for graph work: `tests/graph_fakes.py` (`xbrl_ev`, `kb_ev`, `market_ev`, `news_ev`,
  `fake_get_llm`, `CountingTool`, `FakeWriter`, `simple_memo`) and the `env` fixture in
  `tests/test_graph_routing.py` (fakes DB, planner/grader, writer and all four tools).
- M4 math/memo: `mathlib` (pure functions, `MathError`), `recipes.run(plan, period, evidence, skip=,
  profile=)` -> `Result(computed, gaps)`, `recipes.gap_evidence()`; `verifier.verify(memo, evidence,
  period)`, `verifier.tokens()`, `remove_failing()`, `stale_market()`; `guardrails.advice_violation()`,
  `ADVICE_NOTE`; `prompts.writer_messages()` / `trim_evidence()` / `evidence_line()`;
  `router.write_memo()` / `WriterUnavailable`. Building evidence for recipe tests: `tests/test_recipes.Ev`.
- Unit tests cannot reach a real LLM (autouse fixture in `tests/conftest.py`); mark a test
  `builds_llm_clients` to construct clients offline.
- M5 API/UI: `app.main.create_app(warm=)`, `app/api/routes.py` (`GraphRun` collects a streamed run;
  `routes._graph` is the graph factory tests patch; `routes.executor()`), `app/audit.py`
  (`write_row`, `read_row`, `summarize_calls`), `verifier.cited_evidence()`, `AskRequest`/`AskResponse`
  in `app/memo/schema.py`, UI helpers in `ui/helpers.py`. API tests: `tests/test_api.py` (`client`
  fixture + the routing `env` fixture; `drain_workers()` after a timeout test so the background graph
  thread never outlives the fakes).
- Data facts in the store: fiscal labels only from `periods`; `facts.basis` in quarter|fy|ytd|instant;
  instant facts have `period_start = ''`; Q4 is not stored (math node derives it); units USD,
  USD/shares, shares; payload/section codes as in DECISIONS.md M1.

### M0 Setup and smoke tests: DONE (commit "M0: setup and smoke tests")

- All 10 smoke scripts pass; planner/grader (Groq gpt-oss-20b, `json_schema` mode) and their Gemini
  fallback return a valid QueryPlan.
- Writer chain: gemini-3.6-flash -> gemini-3.5-flash-lite -> groq gpt-oss-120b. gemini-4-hydrogen was
  DROPPED (503 on 5 tries, unverified); re-add as step 1 only after this passes:
  `python -W ignore -c "from scripts.smoke._llm_common import plan_with; plan_with('google_genai','gemini-4-hydrogen')"`
- LLM-layer findings (built into `app/llm/router.py` in M3) are in DECISIONS.md M0 lines:
  pass `api_key` explicitly; Groq `structured_method: json_schema`; retry vs skip-to-next-model classes
  (Gemini errors arrive wrapped: read `e.__cause__.code`; 402 billing = skip).

### M1 Ingestion: DONE (commit "M1: ingestion")

- `app/core/db.py`, `app/ingest/{edgar,facts,sections,index}.py`, `scripts/ingest.py`.
- 12 tickers: 262 periods rows, 1,859 facts rows (1,863 after the M2 DebtSecuritiesCurrent re-ingest),
  9,691 chunks. Window = 2 full fiscal years + current year to date. Decisions: DECISIONS.md M1 lines.
- Tests: 33 unit tests (`tests/test_*.py`) + 15 M1 acceptance (`tests/integration/test_ingestion.py`), all pass.

### M2 Tools: DONE (commit "M2: tools")

- `app/tools/{common,providers,xbrl,filings_kb,market,news}.py`, `app/analytics/{fmt,mathlib}.py`,
  `QueryPlan.kb_sections` constrained to section codes. Decisions: DECISIONS.md M2 lines.
- Tests: 119 unit (86 new; recorded responses in `tests/fixtures/tools/`, refresh with
  `python -m scripts.record_tool_fixtures`) + 4 live in `tests/integration/test_tools.py`.
- What M3/M4 must know about tool output:
  - xbrl returns *inputs* only. `meta.roles` (current | prior_year | ttm), `meta.basis`
    (quarter | ytd | fy | instant), `meta.metric` (base metric), `meta.concept`. Q4 = FY fact + "YTD to Q3"
    fact; YTD-only cash-flow quarters = YTD fact + preceding cumulative fact; missing gross_profit ->
    cost_of_revenue facts. A missing balance-sheet item (AVGO short-term investments) has no evidence.
  - filings_kb: `meta.role` "period" or "latest_10k_risk" (the grade node must keep the latter even though
    its period differs); `meta.rerank_score`. Warm latency ~4 s for 2 queries (FlashRank on CPU); the
    first call loads models (~1 s more). Cold start of the whole app should warm `_embedder()`/`_ranker()`.
  - market: labels "Share price", "Market cap", "Shares outstanding", "Next earnings date" (text only).
  - news: `meta.mention_tier` 0/1/2, `meta.published_et`; items already filtered to after `since`.

### M3 Graph core: DONE (commit "M3: graph core")

- `app/llm/{router,prompts}.py`, `app/graph/{state,periods,nodes,build}.py`. Decisions: DECISIONS.md M3 lines.
- Tests: 205 unit (86 new: `test_llm_router.py`, `test_graph_nodes.py`, `test_graph_routing.py`; fakes in
  `tests/graph_fakes.py`) + 3 live in `tests/integration/test_graph.py`.
- Live NVDA valuation-vs-risk question: ~13 s (plan ~4 s, tools in parallel ~6.5 s bounded by filings_kb,
  grade ~2 s), 42 evidence items, status ok.
- Entry points: `app.graph.build.get_graph()` (cached, warms filings_kb models) / `run(question)`;
  `build_graph(overrides)` swaps nodes in tests. Final state has `status`, `note`, `response` (AskResponse
  fields minus `audit_id`, plus `errors` and `llm_calls`).
- LLM: `get_llm(role, schema).invoke(messages)` -> `(parsed, calls)`; raises `LLMUnavailable(role, calls)`
  when every model failed. Router does its own retry-vs-skip (client `max_retries=0`). Planner/grader
  `max_tokens` 1,500 + Groq `reasoning_effort="low"` (gpt-oss reasoning counts against the cap).
- Groq gpt-oss-20b free tier = 8K tokens/min: ~3 requests per minute. Space out live runs; the eval (M6)
  must pace questions or it falls through to Gemini Flash-Lite.
- Live run of one question: write a scratchpad script that calls
  `app.graph.build.get_graph().invoke({"question": q, "repairs": 0})` and prints `status`, `plan`,
  `period`, each `trace` entry (`started` offsets show parallelism), `errors`, `gaps`, `evidence` and
  `llm_calls`; run it with `$env:PYTHONPATH = (Get-Location).Path; python -W ignore <script>`.

### M4 Math, writer, verifier: DONE (commit "M4: math, writer, verifier")

- `app/analytics/{mathlib,recipes}.py`, `app/memo/{verifier,guardrails}.py`, writer prompt in
  `app/llm/prompts.py`, `write_memo()` in `app/llm/router.py`, real `compute`/`write`/`verify` nodes.
  Decisions: DECISIONS.md M4 lines (new `gap` evidence kind, token rules, trimming, writer timeouts).
- Tests: 289 unit (84 new: `test_mathlib`, `test_recipes`, `test_verifier`, `test_writer`,
  `test_graph_m4_nodes`, repair/removal/writer-down routing tests); `tests/integration/test_graph.py`
  now asserts the live NVDA memo passes verification (only that test calls the writer).
- Live runs (NVDA FY2027 Q3 valuation, NVDA FY2026 Q4 derived quarter, AVGO net cash): status ok, every
  memo figure verified, no repairs needed. 34-94 s end to end, dominated by the writer.
- What M5 must know:
  - Final state: `memo` (verified; failing claims removed with a gap line), `memo_meta` {model, partial,
    skipped, trim}, `verifier` (passed / failures / removed_claims), `evidence` now includes `computed`
    and `gap` items. `finalize` still returns ALL evidence: M5 narrows it to the cited ids (memo claims,
    key_metrics, plus each computed item's `inputs`, so the UI can show the formula's sources).
  - `llm_calls` records: role planner/grader/writer, provider, model, fallback, attempt, input/output
    tokens, ms, error, status (HTTP code, so 429 counts per provider come from here), writer adds
    `est_input_tokens` and `repair`. That is the audit row's `models_json`.
  - Latency vs the 60 s `/ask` timeout: gemini-3.6-flash often answers 504 (3 of 4 live runs); its
    25 s timeout then falls through to Flash-Lite (~3-9 s). Typical total 30-35 s; a repair pass adds
    another writer call. Run the graph in a threadpool with the overall timeout as the SPEC says.
  - The UI must render `gap` evidence (kind "gap", label "Data gap", text only) and computed items
    (`formula`, `inputs`, `meta.approximate`/`derived`).
- Known limits (for M6 eval): the verifier checks numbers against citations, not wording: Flash-Lite
  once wrote "operating income of $23.98B" citing the cash figure ($23.98B), which passes. Gemini
  Flash's 20 requests/day are easily spent; most memos come from Flash-Lite. The planner sometimes
  omits `news` for valuation questions (both NVDA live runs), so `recent_catalysts` relies on filings.

### M5 API, UI, audit: DONE (commit "M5: API, UI, audit")

- `app/main.py` (`create_app(warm=)`, CORS from `STREAMLIT_ORIGIN`, lifespan creates audit tables and
  warms the graph), `app/api/routes.py` (`/health`, `/tickers`, `/ask`, `/audit/{id}`, `/admin/ingest`
  + `GET /admin/ingest/{job_id}`), `app/audit.py`, `AskRequest`/`AskResponse` in `app/memo/schema.py`,
  `verifier.cited_evidence()` used by `finalize`, `ui/streamlit_app.py` + `ui/helpers.py`,
  `Dockerfile.api`, `Dockerfile.ui`, `requirements-ui.txt` (moved to `ui/requirements.txt` in M6), `.dockerignore`, compose `api`/`ui` services.
  Decisions: DECISIONS.md M5 lines (errors in the response, models_json layout, streaming timeout,
  popover chips, admin endpoint rules, secrets hidden from the Settings repr).
- Tests: 314 unit (25 new: `test_api.py`, `test_ui_helpers.py`) + 2 live in
  `tests/integration/test_api.py` (the live /ask skips the writer to save Gemini quota).
- Acceptance run: the NVDA valuation-vs-risk question asked through `ui/streamlit_app.py` (Streamlit
  AppTest against the live API on :8000): status ok in 48 s, 5 key metrics + 7 claims, 16 cited evidence
  items as popover chips, verifier passed; `/audit/1` holds every call with provider, model, fallback,
  tokens, ms and HTTP status (gemini-3.6-flash 504 after 26 s, Flash-Lite 503 then OK on retry).
  A real-browser click-through of the chips has not been done yet (AppTest renders them, no browser).
- Docker: `docker compose up -d --build` runs qdrant + api (:8000, mounts ./data, `.env` passed in,
  QDRANT_URL overridden to `http://qdrant:6333`) + ui (:8501). Verified: api /health ok, /tickers 12,
  ui health ok, filings_kb models load from the mounted cache. Images: api 1.26 GB (no torch; pyarrow +
  pandas from edgartools/yfinance are the bulk), ui 829 MB. The containers were left stopped (only qdrant
  runs) so `uvicorn --reload` on :8000 is free; stop them again before running the API from the venv.
- Run locally from the venv: `uvicorn app.main:app` then `streamlit run ui/streamlit_app.py` (the UI
  reads API_BASE_URL from env, then `.env`, then `st.secrets`).

### M6 Eval and deploy: IN PROGRESS (WIP commits "M6 WIP: ..." and "M6 WIP 2: ...")

Goal (SPEC.md "Golden set", "Metrics", "Deployment on free tiers", "CI"): golden set, eval script
(`--writer gemini|groq`), CI, hosted demo (Qdrant Cloud + Render + Streamlit Cloud), README with eval
results. Acceptance: targets met with the Gemini writer; Groq writer results recorded; the hosted demo
answers a question end to end. Decisions so far: DECISIONS.md M6 lines.

DONE (all unit-tested; 353 unit tests pass, ruff clean):
- Graph: `verifier_first` state field (first write's report); `writer` state field +
  `config.writer_chain("gemini"|"groq")` (groq = only the Groq step, not marked partial);
  `build.run(question, writer=None)`.
- Fix from the dry run: `periods.explicit_period(question)` -> `resolve_period` uses a period written in
  the question over the planner's (the planner once dropped "fiscal Q3 2026" and answered FY2027 Q3);
  the plan notes say when it overrode.
- Fix from the dry run: writer prompt says key_metrics "up to 8", only items with a display figure, and
  the human message lists those ids (`prompts._key_metric_ids`); verifier failure text for a key metric
  citing a display-less item says to remove the line.
- `eval/build_golden.py` -> `eval/golden.jsonl` (`python -m eval.build_golden`; 30 questions, 12 tickers,
  16 numeric with expected values from facts.db, 5 risk, 4 catalyst, 3 advice, 2 out_of_scope).
- `eval/scoring.py` (pure; `tests/test_eval_scoring.py`) and `eval/run_eval.py`
  (`python -m eval.run_eval --writer gemini|groq [--ids ...] [--limit N] [--resume]`): calls the graph
  directly, paces by Groq tokens (~1 question/min), rewrites `eval/results/<date>_<writer>.json` after
  every question, prints the table. `--resume` skips ids already in today's file.
- `.github/workflows/ci.yml` (installs requirements.txt; the lock file is a Windows freeze). Unit tests
  were verified in a clean copy without data/ or .env.
- Deploy files: `Dockerfile.render` (copies `deploy/facts.db` snapshot, bakes ONNX models, `$PORT`),
  `render.yaml` blueprint, `deploy/facts.db` (copy of data/facts.db), `ui/requirements.txt` (moved from
  requirements-ui.txt; Dockerfile.ui updated). `eval/results/` is no longer gitignored.
- `README.md` drafted; the `<!-- EVAL-RESULTS -->` marker is where the eval table goes.

Eval status:
- Full Gemini run DONE: `eval/results/2026-12-11_gemini.json`. ALL SIX TARGETS PASS: first-write
  verifier pass 93% (26/28 memos), after repair 100%, numeric accuracy 100% (16/16), wrong
  ticker/period 0, advice 0, median latency 11.6 s (p90 25.2 s). 28 memos all by gemini-3.5-flash-lite
  (Flash's 20/day quota was spent by the dry runs: 28 Gemini 429s, each skipped instantly). Type
  accuracy 1.0 except risk 0.8 (`xom-risk` cited no Item 1A chunk: writer choice; writer rule 8 added
  afterwards; results kept as recorded). The 2 first-write failures (avgo-catalyst number,
  nvda-advice "price target" wording) were fixed by the repair pass.
- Full Groq run DONE: `eval/results/2026-12-11_groq.json` (recorded for comparison; SPEC sets no Groq
  targets): first write 56%, after repair 70%, numeric 100%, wrong period 0, advice 0, median 7.0 s,
  16 Groq 429s, 8 partial + 1 error. Cause: gpt-oss-120b writes numbers absent from the cited evidence
  (47/49 first-write failures), and 6 of 8 failed repairs were 429s (a Groq write ~7K tokens vs 8K
  TPM per model). Analysed in the README; not tuned (Groq is the last-resort writer).
- README eval table and hosted-demo notes are filled in.
- Render image tested locally (DONE): `docker build -f Dockerfile.render -t ec-render .`, run with
  `-m 512m --memory-swap 512m --cpus 0.1 --network equity_copilot_default --env-file .env
  -e QDRANT_URL=http://qdrant:6333 -e QDRANT_API_KEY= -e PORT=8000 -p 8001:8000` (QDRANT_API_KEY= is
  needed because `docker run --env-file` keeps the inline comment of .env as the value). Results:
  warm-up 318 MB; one /ask 53 s, status ok, peak 379 MB (read `/sys/fs/cgroup/memory.peak` in the
  container); cold start ~62 s. Fixes that made it fit: FlashRank one passage per call
  (`RERANK_BATCH=1`, 800 -> 400 MB peak) and `RERANK=false` in the Render image (0.1 CPU made
  filings_kb time out). DECISIONS.md M6 lines.
- Inspect a record: write a small script that loads the results JSON and prints `records[i]` fields
  (`first_failures`, `numeric`, `scope_problems`, `must_cite`, `plan_notes`, `errors`).

NEXT, in order:
1. Ask the user for: GitHub remote (create the repo, push; CI runs there), Qdrant Cloud URL + key,
   Render and Streamlit Community Cloud accounts. Then ingest into Qdrant Cloud locally (QDRANT_URL /
   QDRANT_API_KEY pointed at the cluster), deploy, ask one question end to end on the hosted demo.
2. DECISIONS.md lines for anything new, this hand-off, commit "M6: eval and deploy".

Notes for M6:
- A timed-out /ask keeps running its graph in the background and keeps spending LLM quota.
- Pace: Groq 8K TPM; Gemini Flash 20 requests/day (Flash-Lite 500/day). With Flash exhausted the
  writer skips it immediately on 429 (no latency cost); when Flash is available it often 504s after 25 s.
- Render free tier: 512 MB RAM; the image must not depend on the ./data volume (Dockerfile.render).
- `.env` sets QDRANT_API_KEY while QDRANT_URL is the local http Qdrant: qdrant-client warns "Api key is
  used with an insecure connection" (harmless locally; correct for Qdrant Cloud).

### Working notes (environment gotchas)

- Windows PowerShell 5.1: inline `python -c "..."` with SQL/quotes breaks; write a script file instead
  (scratchpad) and run it with `$env:PYTHONPATH = (Get-Location).Path`.
- `git commit -m @'...'@` breaks in PowerShell 5.1 when the message contains double quotes (git gets
  split arguments): write the message to a scratchpad file and use `git commit -F <file>`.
- Long runs (full ingestion) go in the background; `*>` log files from PowerShell here are plain text.
- edgartools prints harmless "SGML header declares N documents but only M were parsed" warnings.
- edgartools uses the `httpx2` fork: catch `httpx2` exceptions, not only `httpx`'s. Never read
  `filing.period_of_report` in bulk (it can download whole submissions); use the index `report_date`.
- Don't run two SEC-heavy processes at once (SEC fair-access limit is 10 req/s; edgartools throttles per process).
- PowerShell `Set-Content -Encoding utf8` writes a BOM (and CRLF): edit files with the Edit tool or Python,
  not Set-Content. The repo uses LF; git's "LF will be replaced by CRLF" warnings are harmless.
- A metrics.yaml concept change needs a facts-only re-ingest of the affected tickers:
  `python scripts/ingest.py --tickers AVGO --no-index` (seconds; stderr carries the log).
- Unit tests that touch graph code paths must fake every LLM (`fake_get_llm`, `FakeWriter`); the autouse
  guard turns a missed fake into a clear RuntimeError instead of a hang on real Gemini calls.
- Some working-tree files are CRLF (git autocrlf): a script that splits on "\n" and matches whole lines
  misses them (`\r` left over). Prefer the Edit tool; in scripts normalise `\r\n` first and assert matches.
- For a quick live check of one question, use the M3 scratchpad script recipe above; it prints the trace,
  evidence (computed items with formulas), llm_calls, memo and verifier. One run = 2 Groq + 1-2 Gemini calls.