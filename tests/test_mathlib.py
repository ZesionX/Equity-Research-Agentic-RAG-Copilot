import math

import pytest

from app.analytics import mathlib as m
from app.analytics.mathlib import MathError


def test_pct_change_basic_and_negative_prior():
    assert m.pct_change(110, 100) == pytest.approx(10.0)
    assert m.pct_change(90, 100) == pytest.approx(-10.0)
    # a loss narrowing from -100 to -50 is a +50% improvement, not -50%
    assert m.pct_change(-50, -100) == pytest.approx(50.0)


def test_pct_change_zero_prior_raises():
    with pytest.raises(MathError):
        m.pct_change(1, 0)


def test_margin():
    assert m.margin(73.6, 100) == pytest.approx(73.6)
    assert m.margin(-5, 100) == pytest.approx(-5.0)
    for rev in (0, -1):
        with pytest.raises(MathError):
            m.margin(1, rev)


def test_ttm_needs_four():
    assert m.ttm([1, 2, 3, 4]) == 10
    for qs in ([1, 2, 3], [1, 2, 3, 4, 5], []):
        with pytest.raises(MathError):
            m.ttm(qs)


def test_derive_q4_and_difference():
    assert m.derive_q4(130_497e6, 91_166e6) == pytest.approx(39_331e6)
    assert m.difference(9, 6) == 3


def test_ratio_non_positive_denominator_is_none():
    assert m.ratio(100, 4) == 25
    assert m.ratio(100, 0) is None
    assert m.ratio(100, -2) is None  # negative TTM EPS -> P/E n/m, never a negative multiple
    assert m.ratio_pct(5, 200) == pytest.approx(2.5)
    assert m.ratio_pct(5, 0) is None


def test_free_cash_flow_capex_sign_ignored():
    assert m.free_cash_flow(100, 30) == 70
    assert m.free_cash_flow(100, -30) == 70


def test_net_cash():
    assert m.net_cash(10, 5, 8) == 7
    assert m.net_cash(10, 0, 18) == -8


@pytest.mark.parametrize("bad", [math.nan, math.inf, None])
def test_non_finite_inputs_raise(bad):
    with pytest.raises(MathError):
        m.pct_change(bad, 1)
    with pytest.raises(MathError):
        m.ttm([1, 2, 3, bad])


def test_market_cap_and_from_millions():
    assert m.from_millions(2.5) == 2_500_000
    assert m.market_cap(10, 5) == 50
    with pytest.raises(MathError):
        m.market_cap(0, 5)
