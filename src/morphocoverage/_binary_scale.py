"""One common power of two for the d engines (private; re-exported by ``statistics``).

Multiplying values by a power of two is exact, and Cohen's d, the zero-spread rule and the
zero-mean rule of ``statistics`` are invariant to a common scale, so the engines that compute
them first bring their values into [0.5, 1): sums of squares then neither overflow (values of
1e200) nor underflow (values of 1e-310), and every value in the normal range gives the same
result bit for bit (ChatGPT review bs).

That holds wherever no value leaves the range of float64 when scaled. Values spanning more
than that range (``2**1020`` and ``2**-1020`` in one test) are not scaled exactly: a small
value becomes 0 or loses digits as a subnormal (ChatGPT review bv, B2). ``scaled_exactly``
says so, after scaling by another power of two where one loses no digit (``1`` beside
``5e-324``: no scaling at all). A value lost that way is at most ``2**-1021`` of the
largest, so far below the rules' thresholds (``RELATIVE_TOLERANCE`` of the mean absolute
value) and the tie allowance that d and the cell-level test are unchanged; what it can
change is a mean whose values cancel (the field-level test's field means), which
``exact_mean`` takes in exact rational arithmetic, rounded once.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

# Relative size below which a mean, a spread or a variance is rounding noise
# of a zero one: a constant such as 0.1 leaves an SD of about 1e-17, not 0.
# Here, below ``statistics`` and ``_repeat_statistics``, which both read it.
RELATIVE_TOLERANCE = 1e-12


def binary_exponent(values: np.ndarray) -> int:
    """The power of two ``k`` that brings the largest finite absolute value into [0.5, 1):
    ``values * 2**k`` (``np.ldexp``) is exact, and every ratio, mean, SD and relative rule
    of this module gives the same result on it, bit for bit, as on the values, wherever
    neither overflows nor underflows. 0 when there is no nonzero finite value."""
    return exponent_of(largest(values))


def largest(values: np.ndarray) -> float:
    """The largest finite absolute value; 0 when there is none."""
    values = np.asarray(values, dtype=float).ravel()
    top = float(np.maximum.reduce(np.abs(values))) if values.size else 0.0
    if not math.isfinite(top):  # an infinite or missing value: the largest of the others
        finite = values[np.isfinite(values)]
        top = float(np.max(np.abs(finite))) if finite.size else 0.0
    return top


def exponent_of(top: float) -> int:
    """``binary_exponent`` of values whose ``largest`` is ``top``."""
    return 0 if top == 0.0 else -math.frexp(top)[1]


def mean_and_var(values: np.ndarray) -> tuple[float, float]:
    """``values.mean()`` and ``values.var(ddof=1)`` of at least two values in one pass, bit
    for bit as numpy gives them: the d engines take both of every resample."""
    n = len(values)
    mean = np.add.reduce(values) / n
    apart = values - mean
    return mean, np.add.reduce(apart * apart) / (n - 1)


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


# The largest power of two an exactly scaled value may reach: the squares of values below
# ``2**500``, summed over millions of them, stay below float64's overflow (``scaled_exactly``).
_HEADROOM = 500


def _scaled_back(arrays: tuple[np.ndarray, ...], exponent: int) -> tuple[np.ndarray, ...] | None:
    """``arrays`` times ``2**exponent`` when every value comes back unchanged, else ``None``."""
    scaled = tuple(np.ldexp(a, exponent) for a in arrays)
    same = all(
        np.array_equal(np.ldexp(s, -exponent), a, equal_nan=True)
        for s, a in zip(scaled, arrays, strict=True)
    )
    return scaled if same else None


def scaled_exactly(*arrays: np.ndarray) -> tuple[tuple[np.ndarray, ...], bool]:
    """``scaled_by_power_of_two(*arrays)`` and whether every finite value comes back
    unchanged when scaled back (ChatGPT review bv, B2). Scaling up never loses a digit.

    When scaling the largest value down into [0.5, 1) would turn a small value into 0 or a
    subnormal that lost digits (``1`` beside ``5e-324``, ``1e-310`` or ``3e-308``), the values
    are scaled down by the largest power of two that loses none instead (none at all, there):
    still exact, with the largest value below ``2**500`` so that no sum of squares overflows,
    and d and every relative rule as on the values. False only when no power of two does both
    (``2**1020`` beside ``2**-1020``); then the arrays come back scaled into [0.5, 1), their
    small values rounded."""
    arrays = tuple(np.asarray(a, dtype=float) for a in arrays)
    if not arrays:
        return arrays, True
    exponent = binary_exponent(np.concatenate([a.ravel() for a in arrays]))
    if exponent == 0:
        return arrays, True
    scaled = tuple(np.ldexp(a, exponent) for a in arrays)
    if exponent > 0 or _scaled_back(arrays, exponent) is not None:
        return scaled, True
    # Losing no digit is monotone in the exponent: the smallest one that loses none.
    low, high = exponent + 1, exponent + _HEADROOM
    if _scaled_back(arrays, high) is None:
        return scaled, False
    while low < high:
        middle = (low + high) // 2
        low, high = (
            (low, middle) if _scaled_back(arrays, middle) is not None else (middle + 1, high)
        )
    return tuple(np.ldexp(a, low) for a in arrays), True


# One side of a comparison: its number of values, their mean and variance.
Side = tuple[int, float, float]


def pooled_sd(first: Side, second: Side) -> float:
    """The SD of both sides together, that of Cohen's d: the root of their variances, each
    weighed by its number of values less one."""
    (n1, _, var1), (n2, _, var2) = first, second
    return math.sqrt(max(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2), 0.0))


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
