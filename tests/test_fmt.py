"""fmt(): every unit and magnitude row of SPEC.md "Display formatting"."""

import pytest

from app.analytics.fmt import fmt


@pytest.mark.parametrize(
    "value,unit,expected",
    [
        # USD: >= 1B -> 2 dp + B; >= 1M -> 1 dp + M; trillions -> T (DECISIONS.md M2)
        (57_006_000_000, "USD", "$57.01B"),
        (1_000_000_000, "USD", "$1.00B"),
        (812_400_000, "USD", "$812.4M"),
        (1_000_000, "USD", "$1.0M"),
        (999_960_000, "USD", "$1.00B"),  # rounds up across the boundary: never "$1,000.0M"
        (994_000_000, "USD", "$994.0M"),
        (999_999, "USD", "$1.0M"),
        (4_520_310_000_000, "USD", "$4.52T"),
        (-2_400_000_000, "USD", "-$2.40B"),
        (512_345, "USD", "$512,345"),
        (0, "USD", "$0"),
        # USD/share
        (1.3, "USD/share", "$1.30"),
        (-0.254, "USD/share", "-$0.25"),
        (182.456, "USD/share", "$182.46"),
        # pct
        (73.6, "pct", "73.6%"),
        (73.649, "pct", "73.6%"),
        (-3.14, "pct", "-3.1%"),
        (-0.04, "pct", "0.0%"),  # no "-0.0%"
        (1234.5, "pct", "1,234.5%"),
        # x
        (45.23, "x", "45.2x"),
        (0.0, "x", "0.0x"),
        # shares
        (24_300_000_000, "shares", "24.30B shares"),
        (812_400_000, "shares", "812.4M shares"),
        # None
        (None, "x", "n/m"),
        (None, "USD", "n/m"),
        (None, None, "n/m"),
    ],
)
def test_fmt(value, unit, expected):
    assert fmt(value, unit) == expected


def test_fmt_unknown_unit_raises():
    with pytest.raises(ValueError):
        fmt(1.0, "EUR")
