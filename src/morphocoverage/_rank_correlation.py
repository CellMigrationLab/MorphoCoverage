"""Spearman's rank correlation with a p-value that holds for few fields (private).

The one implementation, used by the acquisition-order check (``order_check``) and by the check
of whether field size and field mean are related (``strategies._averaging_cv``):

- ``spearman``: rho and its two-sided p-value, exact up to ``EXACT_MAX`` pairs;
- ``smallest_spearman_p``: the smallest p-value the same values could give in any pairing, so
  a caller can tell "nothing found" from "nothing could have been found".

Above ``EXACT_MAX`` pairs scipy's t approximation takes over. It is slightly smaller than the
exact p-value there (by at most 0.009 at 9 pairs and 0.007 at 10, for exact p-values below 0.1),
so a test at 5% flags 5.9% of independent samples of 9 pairs and 5.4% of 10 (every pairing
enumerated), against 4.6% of 8 pairs with the exact p-value.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np
from scipy import stats

# Up to this many pairs the Spearman p-value is exact (every pairing enumerated,
# 8! = 40,320); above it scipy's t approximation, which is close from about 9 on.
EXACT_MAX = 8


@lru_cache(maxsize=EXACT_MAX)
def _pairings(n: int) -> np.ndarray:
    """Every permutation of ``range(n)``, one per row."""
    return np.array(list(itertools.permutations(range(n))))


def spearman(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Spearman's rho and its two-sided p-value; exact for few pairs.

    With few pairs scipy's t approximation is far off: a perfect rank order of 4
    fields gives p = 0, where the exact permutation p-value is 2/24 = 0.083, and
    under independence it flagged 8% of samples of 4 or 5 fields at 5%. The
    exact p-value is the share of pairings with a ``|rho|`` at least as large; it
    permutes the ranks of one side against those of the other (ties keep their
    mid-ranks), so it holds for any tie pattern. A side that is constant or holds a
    missing value has no rho: both are NaN.
    """
    result = stats.spearmanr(first, second)
    rho = float(result.statistic)
    if math.isnan(rho):
        return rho, float("nan")
    if len(first) > EXACT_MAX:
        return rho, float(result.pvalue)
    x, y = stats.rankdata(first), stats.rankdata(second)
    x, y = x - x.mean(), y - y.mean()
    permuted = (y[_pairings(len(y))] @ x) / math.sqrt(float((x**2).sum() * (y**2).sum()))
    # A small tolerance, so rounding cannot leave out pairings as extreme as the observed one.
    return rho, float(np.mean(np.abs(permuted) >= abs(rho) - 1e-9))


def smallest_spearman_p(first: np.ndarray, second: np.ndarray) -> float:
    """The smallest p-value ``spearman`` could give for these values, however they were paired.

    The most extreme pairings are the two sorted ones (both ascending, or one descending).
    Without ties it is 2/n!: 0.083 for 4 pairs, 0.017 for 5; ties make it larger.
    """
    x, y = np.sort(first), np.sort(second)
    return min(spearman(x, y)[1], spearman(x, y[::-1])[1])


__all__ = ["EXACT_MAX", "smallest_spearman_p", "spearman"]
