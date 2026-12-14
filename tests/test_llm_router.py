"""LLM router: retry vs skip classes, fallback order, audit records (no network)."""

from __future__ import annotations

import groq
import httpx
import pytest
from google.genai import errors as genai_errors
from langchain_core.messages import AIMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from app.llm import router
from app.llm.router import LLMUnavailable, StructuredLLM, classify, role_configs
from app.memo.schema import QueryPlan

_REQ = httpx.Request("POST", "https://api.example/v1")


def groq_status(cls, code: int, msg: str = "err"):
    return cls(msg, response=httpx.Response(code, request=_REQ), body=None)


def gemini_wrapped(code: int, msg: str = "err") -> Exception:
    cause = (genai_errors.ServerError if code >= 500 else genai_errors.ClientError)(
        code, {"error": {"code": code, "message": msg, "status": "X"}}
    )
    try:
        raise ChatGoogleGenerativeAIError(f"Error calling model ({code}): {msg}") from cause
    except ChatGoogleGenerativeAIError as e:
        return e


@pytest.mark.parametrize(
    "exc,expected",
    [
        (groq_status(groq.RateLimitError, 429), "retry"),
        (groq_status(groq.InternalServerError, 503), "retry"),
        (groq.APIConnectionError(request=_REQ), "retry"),
        (groq.APITimeoutError(request=_REQ), "retry"),
        (groq_status(groq.BadRequestError, 400, "tool_use_failed"), "skip"),
        (groq_status(groq.AuthenticationError, 401), "skip"),
        (gemini_wrapped(429, "Resource exhausted"), "retry"),
        (gemini_wrapped(503, "high demand"), "retry"),
        (gemini_wrapped(504, "DEADLINE_EXCEEDED"), "retry"),
        (gemini_wrapped(408), "retry"),
        (gemini_wrapped(402, "billing"), "skip"),
        (gemini_wrapped(403), "skip"),
        (gemini_wrapped(429, "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel"), "skip"),
        (httpx.ReadTimeout("slow"), "retry"),
        (ValueError("boom"), "skip"),
        (router.ParseFailure("bad json"), "skip"),
    ],
)
def test_classify(exc, expected):
    assert classify(exc) == expected


def test_status_code_reads_cause_chain():
    assert router.status_code(gemini_wrapped(503)) == 503
    assert router.error_name(gemini_wrapped(429)) == "ChatGoogleGenerativeAIError(429)"


# --------------------------------------------------------------------------- fake models
class FakeModel:
    """Stands in for a structured-output runnable: pops one scripted outcome per call."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        if out is None:
            return {"raw": AIMessage(content="{"), "parsed": None, "parsing_error": "bad"}
        raw = AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        )
        return {"raw": raw, "parsed": out, "parsing_error": None}


def make(primary, fallback, **kw) -> tuple[StructuredLLM, FakeModel, FakeModel]:
    fakes = {"groq": FakeModel(primary), "google_genai": FakeModel(fallback)}
    sleeps: list[float] = []
    llm = StructuredLLM(
        "planner",
        QueryPlan,
        role_configs("planner"),
        builder=lambda cfg, _schema: fakes[cfg["provider"]],
        sleep=sleeps.append,
        **kw,
    )
    llm.sleeps = sleeps  # type: ignore[attr-defined]
    return llm, fakes["groq"], fakes["google_genai"]


PLAN = QueryPlan(ticker="NVDA")


def test_primary_success_records_usage():
    llm, p, f = make([PLAN], [])
    parsed, calls = llm.invoke([("human", "q")])
    assert parsed is PLAN and p.calls == 1 and f.calls == 0
    (c,) = calls
    assert c["provider"] == "groq" and c["fallback"] is False
    assert (c["input_tokens"], c["output_tokens"]) == (11, 7) and "error" not in c


def test_retryable_error_retries_same_model_once():
    llm, p, f = make([groq_status(groq.RateLimitError, 429), PLAN], [])
    parsed, calls = llm.invoke("q")
    assert parsed is PLAN and p.calls == 2 and f.calls == 0
    assert calls[0]["error"] == "RateLimitError(429)" and calls[0]["status"] == 429
    assert llm.sleeps == [1.0]


def test_retryable_twice_falls_back():
    err = groq_status(groq.InternalServerError, 500)
    llm, p, f = make([err, err], [PLAN])
    parsed, calls = llm.invoke("q")
    assert parsed is PLAN and p.calls == 2 and f.calls == 1
    assert [c["fallback"] for c in calls] == [False, False, True]


def test_non_retryable_skips_without_retry():
    llm, p, f = make([groq_status(groq.BadRequestError, 400)], [PLAN])
    parsed, _ = llm.invoke("q")
    assert parsed is PLAN and p.calls == 1 and f.calls == 1 and llm.sleeps == []


def test_parse_failure_skips_to_fallback():
    llm, p, f = make([None], [PLAN])
    parsed, calls = llm.invoke("q")
    assert parsed is PLAN and p.calls == 1 and calls[0]["error"] == "ParseFailure"


def test_all_fail_raises_with_records():
    llm, _, _ = make(
        [groq_status(groq.BadRequestError, 400)], [gemini_wrapped(402), gemini_wrapped(402)]
    )
    with pytest.raises(LLMUnavailable) as ei:
        llm.invoke("q")
    assert [c["model"] for c in ei.value.calls] == ["openai/gpt-oss-20b", "gemini-3.5-flash-lite"]


def test_role_configs_fallback_drops_groq_method():
    primary, fallback = role_configs("grader")
    assert primary["structured_method"] == "json_schema"
    assert fallback["provider"] == "google_genai" and "structured_method" not in fallback
    assert primary["reasoning_effort"] == "low" and "reasoning_effort" not in fallback
    assert fallback["max_tokens"] == primary["max_tokens"]


def test_limiter_starts_with_a_full_bucket(monkeypatch):
    monkeypatch.setattr(router, "_LIMITERS", {})
    lim = router.limiter_for("gemini-3.6-flash")
    assert lim.available_tokens == 1.0
    assert lim.acquire(blocking=False) is True  # first call does not wait
    assert lim.acquire(blocking=False) is False  # the second one does


def test_limiter_is_per_model():
    a = router.limiter_for("openai/gpt-oss-20b")
    assert a is router.limiter_for("openai/gpt-oss-20b")
    assert a is not router.limiter_for("gemini-3.5-flash-lite")


@pytest.mark.builds_llm_clients
@pytest.mark.parametrize("role", ["planner", "grader"])
def test_real_clients_build_offline(role, monkeypatch):
    """init_chat_model accepts every parameter we pass, for both providers (no request sent)."""
    monkeypatch.setattr(router, "_api_key", lambda _provider: "test-key")
    for cfg in role_configs(role):
        runnable = router.build_structured(cfg, QueryPlan)
        assert hasattr(runnable, "invoke")
