"""Run the golden set through the graph and score it (SPEC.md, "Metrics").

    python -m eval.run_eval --writer gemini             # all 30 questions
    python -m eval.run_eval --writer groq --ids tsla-advice nvda-risk
    python -m eval.run_eval --writer gemini --limit 3   # dry run
    python -m eval.run_eval --writer gemini --resume    # skip ids already in today's file

Calls the graph directly (no API, no audit row). Questions are paced by Groq tokens: after
each question the runner waits until that question's Groq tokens fit under GROQ_TPM_BUDGET per
minute (the free tier allows 8K). Results are written after every question to
`eval/results/<date>_<writer>.json`, so a run that stops can be resumed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Any

from app.core.config import WRITERS, get_settings
from eval import scoring

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
GROQ_TPM_BUDGET = 7000  # tokens per minute, below the 8K free-tier ceiling


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_period_ends() -> scoring.PeriodEnds:
    conn = sqlite3.connect(f"file:{get_settings().FACTS_DB_PATH}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT ticker, fiscal_year, fiscal_period, period_end FROM periods "
            "WHERE form LIKE '10-%' AND fiscal_year IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    return {(t, fy, fp): end for t, fy, fp, end in rows}


def groq_tokens(calls: list[dict[str, Any]]) -> int:
    return sum(
        (c.get("input_tokens") or c.get("est_input_tokens") or 0) + (c.get("output_tokens") or 0)
        for c in calls
        if c.get("provider") == "groq"
    )


def pace_wait(tokens: int, elapsed_s: float, budget: int = GROQ_TPM_BUDGET) -> float:
    """Seconds to wait so that `tokens` spent over `elapsed_s` stays under `budget`/minute."""
    return max(0.0, 60.0 * tokens / budget - elapsed_s)


def run_one(graph: Any, row: dict[str, Any], writer: str) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    try:
        state = graph.invoke({"question": row["question"], "repairs": 0, "writer": writer})
    except Exception as e:  # the graph contains failures; this is a last resort
        logging.exception("question %s raised", row["id"])
        state = {"status": "exception", "errors": [f"{type(e).__name__}: {e}"]}
    return state, time.perf_counter() - t0


def results_path(writer: str, day: date | None = None) -> Path:
    return RESULTS_DIR / f"{(day or date.today()).isoformat()}_{writer}.json"


def write_results(path: Path, writer: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    summary = scoring.summarize(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "writer": writer,
        "date": path.stem.split("_")[0],
        "summary": summary,
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def fmt_rate(v: float | None) -> str:
    return "-" if v is None else f"{v:.0%}"


def table(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        f"{'id':<18} {'status':<8} {'s':>5} {'1st':>4} {'fin':>4} {'num':>4} {'ok':>3}  writer",
    ]
    for r in records:
        num = (
            "-"
            if not r["numeric"]
            else ("y" if all(n["ok"] for n in r["numeric"].values()) else "N")
        )
        yn = {True: "y", False: "N", None: "-"}
        lines.append(
            f"{r['id']:<18} {r['status']:<8} {r['latency_s']:>5.1f} {yn[r['first_pass']]:>4} "
            f"{yn[r['final_pass']]:>4} {num:>4} {yn[r['type_ok']]:>3}  {r['writer_model'] or '-'}"
        )
    t = summary["targets"]
    mark = {True: "PASS", False: "FAIL", None: "n/a"}
    lines += [
        "",
        f"{'metric':<34} {'value':>10}  target",
        f"{'verifier pass, first write':<34} {fmt_rate(summary['first_write_pass_rate']):>10}  "
        f">= 85%  {mark[t['first_write_pass_rate']]}",
        f"{'verifier pass, after repair':<34} {fmt_rate(summary['after_repair_pass_rate']):>10}  "
        f">= 95%  {mark[t['after_repair_pass_rate']]}",
        f"{'numeric accuracy':<34} {fmt_rate(summary['numeric_accuracy']):>10}  "
        f"100%    {mark[t['numeric_accuracy']]}  ({summary['numeric_checked']} figures)",
        f"{'wrong ticker/period evidence':<34} {summary['wrong_ticker_or_period']:>10}  "
        f"0       {mark[t['wrong_ticker_or_period']]}",
        f"{'advice language in memos':<34} {summary['advice_in_memo']:>10}  "
        f"0       {mark[t['advice_in_memo']]}",
        f"{'median latency (s)':<34} {summary['median_latency_s'] or '-':>10}  "
        f"< 30    {mark[t['median_latency_s']]}  (p90 {summary['p90_latency_s']})",
        f"{'429 responses per provider':<34} {json.dumps(summary['rate_limited_429']):>10}",
        f"{'type accuracy':<34} {json.dumps(summary['type_accuracy'])}",
        f"{'writer models':<34} {json.dumps(summary['writer_models'])}",
        f"{'status':<34} {json.dumps(summary['status'])}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--writer", choices=WRITERS, default="gemini")
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--resume", action="store_true", help="skip ids already in today's file")
    ap.add_argument("--min-gap", type=float, default=5.0, help="seconds between questions")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    rows = load_golden()
    if args.ids:
        unknown = set(args.ids) - {r["id"] for r in rows}
        if unknown:
            ap.error(f"unknown ids: {sorted(unknown)}")
        rows = [r for r in rows if r["id"] in args.ids]
    if args.limit:
        rows = rows[: args.limit]

    path = results_path(args.writer)
    records: list[dict[str, Any]] = []
    if args.resume and path.exists():
        records = json.loads(path.read_text(encoding="utf-8"))["records"]
        done = {r["id"] for r in records}
        rows = [r for r in rows if r["id"] not in done]
        print(f"resuming: {len(done)} done, {len(rows)} to run")

    from app.graph.build import get_graph  # heavy import: after argument errors

    graph = get_graph()
    period_ends = load_period_ends()
    for i, row in enumerate(rows, 1):
        state, latency = run_one(graph, row, args.writer)
        rec = scoring.score(row, state, latency, period_ends)
        records = [r for r in records if r["id"] != rec["id"]] + [rec]
        write_results(path, args.writer, records)
        print(
            f"[{i}/{len(rows)}] {rec['id']}: {rec['status']} in {rec['latency_s']} s, "
            f"first {rec['first_pass']}, final {rec['final_pass']}, ok {rec['type_ok']}, "
            f"writer {rec['writer_model']}",
            flush=True,
        )
        if i < len(rows):
            wait = max(args.min_gap, pace_wait(groq_tokens(state.get("llm_calls") or []), latency))
            time.sleep(wait)
    summary = write_results(path, args.writer, records)
    print()
    print(table(summary, records))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
