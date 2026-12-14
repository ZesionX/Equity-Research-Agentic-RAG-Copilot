"""LLM layer (SPEC.md, "LLM layer"): the only module that creates LLM clients.

`get_llm(role, schema)` returns a `StructuredLLM` for the planner or grader: the role's model,
then its one fallback on the other provider. Deviations from the SPEC snippet (DECISIONS.md M0/M3):

- rate limiters are keyed per *model* (`RATE_LIMITS`), not per provider;
- `api_key` is passed explicitly (keys live in Settings, not os.environ);
- the structured-output method comes from each config entry (`structured_method`, Groq =
  json_schema);
- retries are done here, not by the client libraries or `.with_fallbacks()`: a retryable error
  (rate limit, timeout, 5xx, connection) is retried on the same model with a short backoff, any
  other error (400, 401/403, 402 billing, unparseable output, daily quota) skips straight to the
  next model. Gemini errors arrive wrapped in langchain exceptions, so the classifier reads the
  status code from the `__cause__` chain;
- every call returns a record (role, provider, model, tokens, latency, fallback used, errors)
  for the audit row.

`write_memo()` runs the writer chain (`WRITER_CHAIN`) step by step, rebuilding the prompt for
each step's input budget; same retry-vs-skip rule (one retry on the same step, then the next).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel

from app.core.config import LLM_FALLBACKS, LLM_ROLES, RATE_LIMITS, WRITER_CHAIN, get_settings
from app.llm.prompts import writer_messages
from app.memo.schema import Evidence, Memo, VerifierFailure

log = logging.getLogger(__name__)

LLM_TIMEOUT_S = 60
RETRY_BACKOFF_S = (1.0, 3.0)  # sleep before retry 1, 2 on the same model
DEFAULT_MAX_RETRIES = 1  # per model; keeps planner/grader well inside the 45 s request budget
WRITER_SLOW_FAIL_S = 10.0  # a writer attempt that failed after this long is not retried

Builder = Callable[[dict[str, Any], type[BaseModel]], Any]


class LLMUnavailable(RuntimeError):
    """Every model for a role failed. `calls` holds one record per attempt."""

    def __init__(self, role: str, calls: list[dict[str, Any]]):
        self.role, self.calls = role, calls
        tried = ", ".join(f"{c['model']}: {c.get('error')}" for c in calls)
        super().__init__(f"{role}: all models failed ({tried})")


class ParseFailure(RuntimeError):
    """The model answered but its output did not parse into the schema (skip, no retry)."""


# --------------------------------------------------------------------------- rate limiters
_LIMITERS: dict[str, Any] = {}
_LIMITERS_LOCK = threading.Lock()


def limiter_for(model: str) -> Any:
    """One InMemoryRateLimiter per model, shared by every role and thread."""
    from langchain_core.rate_limiters import InMemoryRateLimiter

    with _LIMITERS_LOCK:
        if model not in _LIMITERS:
            cfg = RATE_LIMITS.get(model, {"requests_per_second": 0.2, "max_bucket_size": 1})
            lim = InMemoryRateLimiter(check_every_n_seconds=0.1, **cfg)
            # Start full: a fresh process has made no calls, and an empty bucket would make the
            # first writer call wait a whole interval (15 s at Gemini Flash's 4 RPM).
            lim.available_tokens = float(cfg["max_bucket_size"])
            _LIMITERS[model] = lim
        return _LIMITERS[model]


# --------------------------------------------------------------------------- error classes
def _status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int) and 100 <= v < 600:
            return v
    return None


def _chain(exc: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in out and len(out) < 6:
        out.append(cur)
        cur = cur.__cause__ or cur.__context__
    return out


def is_daily_quota(exc: BaseException) -> bool:
    text = " ".join(str(e) for e in _chain(exc)).lower()
    return "perday" in text or "per day" in text or "requests per day" in text


def classify(exc: BaseException) -> str:
    """'retry' (same model again) or 'skip' (next model). See module docstring."""
    if isinstance(exc, ParseFailure):
        return "skip"
    for e in _chain(exc):
        if isinstance(e, httpx.TimeoutException | httpx.TransportError | TimeoutError):
            return "retry"
        try:
            import groq

            if isinstance(e, groq.APIConnectionError):  # includes APITimeoutError
                return "retry"
        except ImportError:  # pragma: no cover
            pass
        code = _status_code(e)
        if code is None:
            continue
        if code == 429:
            return "skip" if is_daily_quota(exc) else "retry"
        return "retry" if code == 408 or code >= 500 else "skip"
    name = type(exc).__name__.lower()
    return "retry" if "timeout" in name else "skip"


def status_code(exc: BaseException) -> int | None:
    """HTTP status of an error or of any error in its cause chain."""
    return next((c for c in map(_status_code, _chain(exc)) if c), None)


def error_name(exc: BaseException) -> str:
    code = status_code(exc)
    return f"{type(exc).__name__}({code})" if code else type(exc).__name__


# --------------------------------------------------------------------------- clients
def _api_key(provider: str) -> str:
    s = get_settings()
    return s.GROQ_API_KEY if provider == "groq" else s.GOOGLE_API_KEY


def build_structured(cfg: dict[str, Any], schema: type[BaseModel]) -> Any:
    """A structured-output runnable returning {raw, parsed, parsing_error}. Client-level
    retries are off: `StructuredLLM` does them, with the error classes above."""
    from langchain.chat_models import init_chat_model

    extra: dict[str, Any] = {}
    if cfg.get("reasoning_effort"):  # Groq gpt-oss and Gemini 3 (thinking_level) both accept it
        extra["reasoning_effort"] = cfg["reasoning_effort"]
    llm = init_chat_model(
        cfg["model"],
        model_provider=cfg["provider"],
        api_key=_api_key(cfg["provider"]),
        temperature=cfg.get("temperature", 0),
        max_tokens=cfg.get("max_tokens"),
        rate_limiter=limiter_for(cfg["model"]),
        max_retries=0,
        timeout=cfg.get("timeout_s", LLM_TIMEOUT_S),
        **extra,
    )
    kwargs: dict[str, Any] = {"include_raw": True}
    if cfg.get("structured_method"):
        kwargs["method"] = cfg["structured_method"]
    return llm.with_structured_output(schema, **kwargs)


def _usage(raw: Any) -> tuple[int | None, int | None]:
    u = getattr(raw, "usage_metadata", None) or {}
    return u.get("input_tokens"), u.get("output_tokens")


@dataclass
class StructuredLLM:
    """Primary model, then fallbacks, each tried up to 1 + max_retries times on retryable
    errors. `invoke` returns (parsed, calls) where calls are audit records, one per attempt."""

    role: str
    schema: type[BaseModel]
    configs: list[dict[str, Any]]
    builder: Builder = build_structured
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_s: Sequence[float] = RETRY_BACKOFF_S
    sleep: Callable[[float], None] = time.sleep
    _runnables: dict[int, Any] = field(default_factory=dict, repr=False)

    def _runnable(self, i: int) -> Any:
        if i not in self._runnables:
            self._runnables[i] = self.builder(self.configs[i], self.schema)
        return self._runnables[i]

    def invoke(self, messages: Any) -> tuple[BaseModel, list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []
        for i, cfg in enumerate(self.configs):
            for attempt in range(self.max_retries + 1):
                rec: dict[str, Any] = {
                    "role": self.role,
                    "provider": cfg["provider"],
                    "model": cfg["model"],
                    "fallback": i > 0,
                    "attempt": attempt + 1,
                }
                t0 = time.perf_counter()
                try:
                    out = self._runnable(i).invoke(messages)
                    rec["input_tokens"], rec["output_tokens"] = _usage(out.get("raw"))
                    if out.get("parsed") is None:
                        raise ParseFailure(str(out.get("parsing_error"))[:300])
                except Exception as e:  # classified below; never escapes as-is
                    rec["ms"] = int((time.perf_counter() - t0) * 1000)
                    rec["error"] = error_name(e)
                    rec["status"] = status_code(e)
                    calls.append(rec)
                    kind = classify(e)
                    log.warning(
                        "llm %s %s attempt %d failed (%s): %s",
                        self.role,
                        cfg["model"],
                        attempt + 1,
                        kind,
                        str(e)[:200],
                    )
                    if kind == "retry" and attempt < self.max_retries:
                        self.sleep(self.backoff_s[min(attempt, len(self.backoff_s) - 1)])
                        continue
                    break  # next model
                rec["ms"] = int((time.perf_counter() - t0) * 1000)
                calls.append(rec)
                return out["parsed"], calls
        raise LLMUnavailable(self.role, calls)


def role_configs(role: str) -> list[dict[str, Any]]:
    primary = LLM_ROLES[role]
    fallback = {**primary, **LLM_FALLBACKS[role]}
    if fallback["provider"] != "groq":
        for key in ("structured_method", "reasoning_effort"):  # Groq-only settings
            fallback.pop(key, None)
    return [primary, fallback]


_CACHE: dict[tuple[str, str], StructuredLLM] = {}
_CACHE_LOCK = threading.Lock()


def get_llm(role: str, schema: type[BaseModel], *, builder: Builder | None = None) -> StructuredLLM:
    """Planner and grader: same prompt, one fallback on the other provider. Clients are built
    lazily and reused (pass `builder` in tests to avoid the network)."""
    if builder is not None:
        return StructuredLLM(role, schema, role_configs(role), builder=builder)
    key = (role, f"{schema.__module__}.{schema.__qualname__}")
    with _CACHE_LOCK:
        if key not in _CACHE:
            _CACHE[key] = StructuredLLM(role, schema, role_configs(role))
        return _CACHE[key]


# --------------------------------------------------------------------------- writer
class WriterUnavailable(RuntimeError):
    """Every writer step failed. `calls` holds one audit record per attempt."""

    def __init__(self, calls: list[dict[str, Any]]):
        self.calls = calls
        tried = ", ".join(f"{c['model']}: {c.get('error')}" for c in calls)
        super().__init__(f"writer: all models failed ({tried})")


def write_memo(
    question: str,
    ticker: str,
    period_label: str,
    evidence: list[Evidence],
    *,
    previous: Memo | None = None,
    repair_notes: list[VerifierFailure] | None = None,
    builder: Builder | None = None,
    chain: list[dict[str, Any]] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Memo, dict[str, Any]]:
    """Walk the writer chain. `.with_fallbacks()` is not used because it resends the same
    prompt, and the Groq step needs a smaller one. Returns (memo, meta) with meta =
    {model, partial, skipped, calls, trim}; raises WriterUnavailable."""
    calls: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for i, step in enumerate(chain or WRITER_CHAIN):
        messages, trim = writer_messages(
            question,
            ticker,
            period_label,
            evidence,
            max_input_tokens=step["max_input_tokens"],
            previous=previous,
            failures=repair_notes,
        )
        runnable = None
        for attempt in range(max_retries + 1):
            rec: dict[str, Any] = {
                "role": "writer",
                "provider": step["provider"],
                "model": step["model"],
                "fallback": i > 0,
                "attempt": attempt + 1,
                "est_input_tokens": trim["est_tokens"],
                "repair": bool(repair_notes),
            }
            t0 = time.perf_counter()
            try:
                runnable = runnable or (builder or build_structured)(step, Memo)
                out = runnable.invoke(messages)
                rec["input_tokens"], rec["output_tokens"] = _usage(out.get("raw"))
                if out.get("parsed") is None:
                    raise ParseFailure(str(out.get("parsing_error"))[:300])
            except Exception as e:  # classified below; never escapes as-is
                rec["ms"] = int((time.perf_counter() - t0) * 1000)
                rec["error"] = error_name(e)
                rec["status"] = status_code(e)
                calls.append(rec)
                kind = classify(e)
                log.warning(
                    "writer %s attempt %d failed (%s): %s",
                    step["model"],
                    attempt + 1,
                    kind,
                    str(e)[:200],
                )
                slow = rec["ms"] >= WRITER_SLOW_FAIL_S * 1000  # a timeout: try the next step
                if kind == "retry" and attempt < max_retries and not slow:
                    sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
                    continue
                skipped.append({"model": step["model"], "error": rec["error"]})
                break
            rec["ms"] = int((time.perf_counter() - t0) * 1000)
            calls.append(rec)
            meta = {
                "model": step["model"],
                "partial": bool(step.get("marks_partial", False)),
                "skipped": skipped,
                "calls": calls,
                "trim": trim,
            }
            return out["parsed"], meta
    raise WriterUnavailable(calls)
