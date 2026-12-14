"""HTTP endpoints (SPEC.md, "FastAPI endpoints and Streamlit UI").

/ask streams the graph (`stream_mode="updates"`) in a worker thread so a timeout can still
return the trace, plan and LLM calls gathered so far. Python cannot stop the thread: a timed-out
graph runs to completion in the background and its result is dropped.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from pydantic import BaseModel, Field

from app import audit
from app.core.config import (
    LLM_FALLBACKS,
    LLM_ROLES,
    ROOT,
    WRITER_CHAIN,
    get_settings,
    load_universe,
)
from app.core.db import connect
from app.graph import build
from app.graph.nodes import DISCLAIMER
from app.memo.schema import AskRequest, AskResponse
from app.tools import common

log = logging.getLogger(__name__)
router = APIRouter()

_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=get_settings().ASK_WORKERS, thread_name_prefix="ask"
            )
        return _executor


# --------------------------------------------------------------------------- health / tickers
def qdrant_ok() -> bool:
    try:
        from app.ingest.index import get_client

        s = get_settings()
        return bool(get_client(s).collection_exists(s.QDRANT_COLLECTION))
    except Exception:
        log.exception("qdrant health check failed")
        return False


def facts_db_ok() -> bool:
    try:
        conn = connect(get_settings().FACTS_DB_PATH, read_only=True)
        try:
            return conn.execute("SELECT COUNT(*) FROM periods").fetchone()[0] > 0
        finally:
            conn.close()
    except Exception:
        log.exception("facts.db health check failed")
        return False


@router.get("/health")
def health() -> dict[str, Any]:
    q, f = qdrant_ok(), facts_db_ok()
    return {
        "status": "ok" if q and f else "degraded",
        "qdrant_ok": q,
        "facts_db_ok": f,
        "models": {
            **LLM_ROLES,
            "fallbacks": LLM_FALLBACKS,
            "writer_chain": [step["model"] for step in WRITER_CHAIN],
        },
    }


@router.get("/tickers")
def tickers() -> list[dict[str, Any]]:
    """Universe with the latest 10-K/10-Q period and filed date per ticker (null if none)."""
    out: list[dict[str, Any]] = []
    try:
        conn = connect(get_settings().FACTS_DB_PATH, read_only=True)
    except Exception as e:
        raise HTTPException(503, f"facts.db unavailable: {type(e).__name__}") from e
    try:
        for ticker, profile in load_universe().items():
            row: dict[str, Any] = {"ticker": ticker, "profile": profile}
            try:
                r = common.latest_report(conn, ticker)
                p = common.FiscalPeriod(r["fiscal_year"], r["fiscal_period"])
                row |= {
                    "fiscal_year": r["fiscal_year"],
                    "fiscal_period": r["fiscal_period"],
                    "period_label": p.label,
                    "period_end": r["period_end"],
                    "form": r["form"],
                    "filed_date": r["filed_date"],
                }
            except (common.ToolError, ValueError):
                row |= {"fiscal_year": None, "fiscal_period": None, "period_label": None}
            out.append(row)
    finally:
        conn.close()
    return out


# --------------------------------------------------------------------------- ask
class GraphRun:
    """Runs one question through the graph, keeping what has been produced so far."""

    def __init__(self, question: str, graph: Any) -> None:
        self.question, self.graph = question, graph
        self.trace: list[dict] = []
        self.llm_calls: list[dict] = []
        self.errors: list[str] = []
        self.plan: Any = None
        self.memo_meta: dict[str, Any] | None = None
        self.response: dict[str, Any] | None = None

    def __call__(self) -> GraphRun:
        try:
            for update in self.graph.stream(
                {"question": self.question, "repairs": 0}, stream_mode="updates"
            ):
                for out in update.values():
                    self._absorb(out or {})
        except Exception as e:  # a bug in a node: report it, never crash the request
            log.exception("graph run failed")
            self.errors.append(f"graph: {type(e).__name__}: {e}")
        return self

    def _absorb(self, out: dict[str, Any]) -> None:
        self.trace += out.get("trace") or []
        self.llm_calls += out.get("llm_calls") or []
        self.errors += out.get("errors") or []
        if out.get("plan") is not None:
            self.plan = out["plan"]
        if out.get("memo_meta"):
            self.memo_meta = out["memo_meta"]
        if out.get("response") is not None:
            self.response = out["response"]

    def partial_response(self, note: str) -> dict[str, Any]:
        """What to return when the run did not reach finalize (timeout or crash)."""
        return {
            "status": "error",
            "note": note,
            "memo": None,
            "evidence": [],
            "plan": self.plan,
            "verifier": None,
            "trace": sorted(self.trace, key=lambda t: t.get("started", 0)),
            "errors": list(self.errors),
            "llm_calls": list(self.llm_calls),
            "disclaimer": DISCLAIMER,
        }


def _graph() -> Any:
    return build.get_graph()


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    s = get_settings()
    t0 = time.perf_counter()
    run = GraphRun(req.question, _graph())
    loop = asyncio.get_running_loop()
    try:
        await asyncio.wait_for(loop.run_in_executor(executor(), run), timeout=s.ASK_TIMEOUT_S)
        if run.response is not None:
            resp = {**run.response, "trace": run.trace}  # run.trace includes finalize's entry
        else:
            resp = run.partial_response("The request failed before an answer.")
    except TimeoutError:
        log.warning("/ask timed out after %.0f s: %r", s.ASK_TIMEOUT_S, req.question[:80])
        resp = run.partial_response(
            f"The request took longer than {s.ASK_TIMEOUT_S:.0f} seconds and was stopped."
        )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    audit_id = await loop.run_in_executor(
        None,
        lambda: audit.write_row(
            s.AUDIT_DB_PATH,
            question=req.question,
            status=resp["status"],
            latency_ms=latency_ms,
            plan=resp.get("plan"),
            evidence=resp.get("evidence"),
            memo=resp.get("memo"),
            verifier=resp.get("verifier"),
            llm_calls=resp.get("llm_calls") or run.llm_calls,
            memo_meta=run.memo_meta,
            trace=resp.get("trace"),
            errors=resp.get("errors"),
        ),
    )
    fields = {k: resp[k] for k in AskResponse.model_fields if k != "audit_id" and k in resp}
    return AskResponse(audit_id=audit_id, **fields)


# --------------------------------------------------------------------------- audit
@router.get("/audit/{audit_id}")
def get_audit(audit_id: int) -> dict[str, Any]:
    row = audit.read_row(get_settings().AUDIT_DB_PATH, audit_id)
    if row is None:
        raise HTTPException(404, f"no audit row {audit_id}")
    return row


# --------------------------------------------------------------------------- admin (stretch)
class IngestRequest(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=12)


JOBS: dict[str, dict[str, Any]] = {}
_ingest_lock = threading.Lock()


def _run_ingest(job_id: str, tickers: list[str]) -> None:
    job = JOBS[job_id]
    log_path = get_settings().CACHE_DIR.parent / f"ingest_{job_id}.log"
    cmd = [sys.executable, str(ROOT / "scripts" / "ingest.py"), "--tickers", *tickers]
    try:
        with open(log_path, "w", encoding="utf-8") as fh:
            job["returncode"] = subprocess.run(
                cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False
            ).returncode
        job["status"] = "done" if job["returncode"] == 0 else "failed"
    except Exception as e:
        job["status"], job["error"] = "failed", f"{type(e).__name__}: {e}"
    finally:
        job["finished"] = time.time()
        _ingest_lock.release()


def _check_admin(key: str | None) -> None:
    expected = get_settings().ADMIN_API_KEY
    if not expected or expected == "change-me":
        raise HTTPException(403, "admin endpoint disabled: set ADMIN_API_KEY")
    if not key or not hmac.compare_digest(key, expected):
        raise HTTPException(401, "bad admin key")


@router.post("/admin/ingest")
def admin_ingest(
    req: IngestRequest,
    background: BackgroundTasks,
    x_admin_key: str | None = Header(default=None),
) -> dict[str, str]:
    """Run scripts/ingest.py for some tickers in the background (one job at a time: SEC
    fair-access limit). Log: data/ingest_<job_id>.log."""
    _check_admin(x_admin_key)
    universe = load_universe()
    tickers = [t.strip().upper() for t in req.tickers]
    unknown = [t for t in tickers if t not in universe]
    if unknown:
        raise HTTPException(422, f"not in the universe: {', '.join(unknown)}")
    if not _ingest_lock.acquire(blocking=False):
        raise HTTPException(409, "an ingestion job is already running")
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "running", "tickers": tickers, "started": time.time()}
    background.add_task(_run_ingest, job_id, tickers)
    return {"job_id": job_id}


@router.get("/admin/ingest/{job_id}")
def admin_ingest_status(job_id: str, x_admin_key: str | None = Header(default=None)) -> dict:
    _check_admin(x_admin_key)
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[job_id]
