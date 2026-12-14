"""Display formatting (SPEC.md, "Display formatting"): one function, `fmt(value, unit)`.

`Evidence.value` keeps full precision; `display` is what the writer copies and what the
verifier compares against, so every displayed number in the app comes from here.
"""

from __future__ import annotations

_SCALES_USD = ((1e12, "T", 2), (1e9, "B", 2), (1e6, "M", 1))
_SCALES_SHARES = ((1e9, "B", 2), (1e6, "M", 1))


def _scaled(a: float, scales: tuple[tuple[float, str, int], ...]) -> tuple[str, str] | None:
    """(number, suffix) for the largest scale `a` reaches after rounding, else None.

    Scales run largest first and the check uses the rounded value, so 999.96M shows as
    "$1.00B", never "$1,000.0M"."""
    for size, suffix, dec in scales:
        if round(a / size, dec) >= 1:
            return f"{a / size:,.{dec}f}", suffix
    return None


def _sign(value: float, body: str) -> str:
    """Prefix "-" only when the shown number is not zero (no "-0.0%")."""
    return f"-{body}" if value < 0 and any(ch in "123456789" for ch in body) else body


def fmt(value: float | None, unit: str | None) -> str:
    """Format a value for display.

    | unit       | rule                                              | example      |
    | USD        | >= 1T: 2 dp + T; >= 1B: 2 dp + B; >= 1M: 1 dp + M; else whole dollars | $57.01B |
    | USD/share  | $ + 2 dp                                          | $1.30        |
    | pct        | 1 dp + %                                          | 73.6%        |
    | x          | 1 dp + x                                          | 45.2x        |
    | shares     | >= 1B: 2 dp + B shares; >= 1M: 1 dp + M shares    | 24.30B shares|
    | value None | n/m                                               | n/m          |
    """
    if value is None:
        return "n/m"
    a = abs(value)
    if unit == "USD":
        scaled = _scaled(a, _SCALES_USD)
        body = f"${scaled[0]}{scaled[1]}" if scaled else f"${a:,.0f}"
    elif unit == "USD/share":
        body = f"${a:,.2f}"
    elif unit == "pct":
        body = f"{a:,.1f}%"
    elif unit == "x":
        body = f"{a:,.1f}x"
    elif unit == "shares":
        scaled = _scaled(a, _SCALES_SHARES)
        body = f"{scaled[0]}{scaled[1]} shares" if scaled else f"{a:,.0f} shares"
    else:
        raise ValueError(f"fmt: unknown unit {unit!r}")
    return _sign(value, body)
