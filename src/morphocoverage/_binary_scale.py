"""One common power of two for the d engines (private; re-exported by ``statistics``).

Multiplying values by a power of two is exact, and Cohen's d, the zero-spread rule and the
zero-mean rule of ``statistics`` are invariant to a common scale, so the engines that compute
them first bring their values into [0.5, 1): sums of squares then neither overflow (values of
1e200) nor underflow (values of 1e-310), and every value in the normal range gives the same
result bit for bit (ChatGPT review bs).

That holds wherever no value leaves the range of float64 when scaled. Values spanning more
than that range (``2**1020`` and ``2**-1020`` in one test) are not scaled exactly: a small
value becomes 0 or loses digits as a subnormal (ChatGPT review bv, B2). ``scaled_exactly``
says so. A value lost that way is at most ``2**-1021`` of the largest, so far below the rules'
thresholds (``RELATIVE_TOLERANCE`` of the mean absolute value) and the tie allowance that d
and the cell-level test are unchanged; what it can change is a mean whose values cancel (the
field-level test's field means), which ``exact_mean`` takes in exact rational arithmetic,
rounded once.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def binary_exponent(values: np.ndarray) -> int:
    """The power of two ``k`` that brings the largest finite absolute value into [0.5, 1):
    ``values * 2**k`` (``np.ldexp``) is exact, and every ratio, mean, SD and relative rule
    of this module gives the same result on it, bit for bit, as on the values, wherever
    neither overflows nor underflows. 0 when there is no nonzero finite value."""
    values = np.asarray(values, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    top = float(np.max(np.abs(finite))) if finite.size else 0.0
    return 0 if top == 0.0 else -int(np.frexp(top)[1])


def scaled_by_power_of_two(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """``arrays`` multiplied by one common power of two (``binary_exponent`` of all of
    them), so that sums of squares neither overflow (values of 1e200) nor underflow (values
    of 1e-310) while d, the zero-spread rule and the zero-mean rule, which are invariant to a
    common scale, stay as computed on the values (ChatGPT review bs). Values in [0.5, 1)
    already are returned as given."""
    arrays = tuple(np.asarray(a, dtype=float) for a in arrays)
    if not arrays:
        return arrays
    exponent = binary_exponent(np.concatenate([a.ravel() for a in arrays]))
    if exponent == 0:
        return arrays
    return tuple(np.ldexp(a, exponent) for a in arrays)


def scaled_exactly(*arrays: np.ndarray) -> tuple[tuple[np.ndarray, ...], bool]:
    """``scaled_by_power_of_two(*arrays)`` and whether every finite value comes back
    unchanged when scaled back: False when a nonzero value became 0 or a subnormal that lost
    digits, so d, the zero-spread rule or a mean of the scaled values may differ from the
    values' own (ChatGPT review bv, B2). Scaling up never loses a digit."""
    arrays = tuple(np.asarray(a, dtype=float) for a in arrays)
    if not arrays:
        return arrays, True
    exponent = binary_exponent(np.concatenate([a.ravel() for a in arrays]))
    if exponent == 0:
        return arrays, True
    scaled = tuple(np.ldexp(a, exponent) for a in arrays)
    if exponent > 0:
        return scaled, True
    exact = all(
        np.array_equal(np.ldexp(s, -exponent), a, equal_nan=True)
        for s, a in zip(scaled, arrays, strict=True)
    )
    return scaled, exact


def _fractions(values: np.ndarray) -> list[Fraction]:
    return [Fraction(float(x)) for x in np.asarray(values, dtype=float).ravel()]


def exact_mean(values: np.ndarray) -> float:
    """The mean of finite ``values`` in exact rational arithmetic, rounded once: no overflow
    (two values of 1e308), and no cancellation (``2**1020, -2**1020, 2**-1020``). NaN when
    empty."""
    exact = _fractions(values)
    if not exact:
        return float("nan")
    return float(sum(exact, Fraction(0)) / len(exact))


def stable_mean(values: np.ndarray) -> float:
    """``np.mean(values)`` when it is finite (bit for bit), else ``exact_mean``: the mean of
    finite values is never an overflow (two control values of 1e308 have the mean 1e308;
    ChatGPT review bv, B2). NaN when empty."""
    values = np.asarray(values, dtype=float)
    if not values.size:
        return float("nan")
    # fallback: an overflowing sum is recomputed exactly just below, never kept
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(np.mean(values))
    if math.isfinite(mean) or not np.isfinite(values).all():
        return mean
    return exact_mean(values)


__all__ = [
    "binary_exponent",
    "exact_mean",
    "scaled_by_power_of_two",
    "scaled_exactly",
    "stable_mean",
]
