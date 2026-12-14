"""providers: transient errors are retried, permanent ones fail at once as ProviderError."""

import finnhub
import pytest
import requests

from app.tools import providers
from app.tools.providers import ProviderError


class _Resp:
    def __init__(self, status):
        self.status_code = status
        self.text = "err"

    def json(self):
        return {"error": "boom"}


def _counting(exc_factory, n_fail):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] <= n_fail:
            raise exc_factory()
        return {"ok": True}

    return fn, calls


@pytest.mark.parametrize(
    "exc",
    [
        lambda: requests.Timeout("t"),
        lambda: requests.ConnectionError("c"),
        lambda: finnhub.FinnhubAPIException(_Resp(429)),
        lambda: finnhub.FinnhubAPIException(_Resp(502)),
    ],
)
def test_transient_error_is_retried(exc):
    fn, calls = _counting(exc, 1)
    assert providers._call("x", fn) == {"ok": True}
    assert calls["n"] == 2


def test_permanent_error_fails_without_retry():
    fn, calls = _counting(lambda: finnhub.FinnhubAPIException(_Resp(401)), 5)
    with pytest.raises(ProviderError, match="x: FinnhubAPIException"):
        providers._call("x", fn)
    assert calls["n"] == 1


def test_retries_are_bounded():
    fn, calls = _counting(lambda: requests.Timeout("t"), 99)
    with pytest.raises(ProviderError):
        providers._call("x", fn)
    assert calls["n"] == providers.ATTEMPTS


def test_empty_finnhub_quote_is_an_error(monkeypatch):
    class Fake:
        def quote(self, t):
            return {"c": 0, "d": None, "dp": None, "h": 0, "l": 0, "o": 0, "pc": 0, "t": 0}

    monkeypatch.setattr(providers, "_finnhub", lambda: Fake())
    with pytest.raises(ProviderError, match="empty quote"):
        providers.finnhub_quote("ZZZZ")
