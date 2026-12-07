"""One common power of two for the d engines (private; re-exported by ``statistics``).

Multiplying values by a power of two is exact, and Cohen's d, the zero-spread rule and the
zero-mean rule of ``statistics`` are invariant to a common scale, so the engines that compute
them first bring their values into [0.5, 1): sums of squares then neither overflow (values of
1e200) nor underflow (values of 1e-310), and every value in the normal range gives the same
result bit for bit (ChatGPT review bs).
"""

from __future__ import annotations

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


__all__ = ["binary_exponent", "scaled_by_power_of_two"]
