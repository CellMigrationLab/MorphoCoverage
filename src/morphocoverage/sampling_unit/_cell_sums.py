"""The cell-level randomization test (private; re-exported as ``contrast_cells.cell_test``)
and its sums: every labelling's |d| from the pooled observations, centred once, by fast
sums or directly (``_null_counts``: the direct computation where the fast sums cannot resolve the
observed labelling)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..statistics import cohen_d
from ._null_counts import (
    count_extreme,
    magnitude,
    monte_carlo_p,
    resolves,
    same_statistic,
    separations,
)


@dataclass(frozen=True)
class CentredSums:
    """The pooled observations of a cell-level test shifted to their centre (d unchanged),
    with their squares; zero spread is judged on the values as given (``scale``), as
    ``cohen_d`` and the field-level test judge it (``_null_counts``).

    Centring removes the values' offset from the sums of squares, not the cancellation of a
    side's squares against its squared sum when a labelling separates its sides almost
    perfectly: ``separations`` (fast) can then read a nonzero spread as none, which
    ``direct`` (two passes) does not (``_null_counts``, ChatGPT review bo)."""

    centred: np.ndarray
    squared: np.ndarray
    n: int
    size: int
    scale: float

    @classmethod
    def of(cls, treated: np.ndarray, control: np.ndarray) -> CentredSums:
        """The sums of ``treated`` then ``control``, pooled and centred once."""
        pooled = np.concatenate([treated, control])
        centred = pooled - pooled.mean()
        return cls(centred, centred**2, len(treated), len(pooled), magnitude(pooled))

    def separations(self, side: np.ndarray, small: bool) -> np.ndarray:
        """The |d| of each labelling whose summed side (treated when ``small``, else
        control) holds the positions of a row of ``side``."""
        n, size = self.n, self.size
        total, total_squared = self.centred.sum(), self.squared.sum()
        first = self.centred[side].sum(axis=1)
        first_squared = self.squared[side].sum(axis=1)
        if not small:
            first, first_squared = total - first, total_squared - first_squared
        second, second_squared = total - first, total_squared - first_squared
        pooled_var = (first_squared - first**2 / n + second_squared - second**2 / (size - n)) / (
            size - 2
        )
        return separations(first / n - second / (size - n), pooled_var, self.scale)

    def direct(self, treated: np.ndarray, control: np.ndarray) -> np.ndarray:
        """The |d| of each labelling whose treated and control sides hold the positions of a
        row of ``treated`` and of ``control``, in two passes: each side's mean, then the
        squares of the deviations from it, so a nearly perfect separation keeps its
        spread."""
        first, second = self.centred[treated], self.centred[control]
        mean_first, mean_second = first.mean(axis=1), second.mean(axis=1)
        within = ((first - mean_first[:, None]) ** 2).sum(axis=1)
        within += ((second - mean_second[:, None]) ** 2).sum(axis=1)
        return separations(mean_first - mean_second, within / (self.size - 2), self.scale)


class CellTest(NamedTuple):
    """One cell-level randomization test: Cohen's d, the p, and whether the test is
    numerically unresolved (``_null_counts.UNRESOLVED``: d defined, p NaN)."""

    d: float
    p: float
    unresolved: bool


def cell_test(
    treated: np.ndarray, control: np.ndarray, n_permutations: int, rng: np.random.Generator
) -> CellTest:
    """Cohen's d on the observations, the randomization p over them, and whether the test is
    unresolved.

    A shuffle whose sides do not vary is a perfect separation (an infinite |d|, extreme)
    when their means differ and undefined (not extreme) when they do not, by the rules the
    field-level test reads (``_null_counts``); NaN p when d itself is undefined (no spread).
    The |d| the shuffles are compared with is the observed labelling's, computed by the same
    arithmetic as every shuffle, so a tie is judged between two results of one arithmetic
    (``_null_counts.count_extreme``): the fast centred sums (``CentredSums.separations``)
    when they agree with the direct two-pass computation on the observed labelling, else
    the direct computation for the observed labelling and every shuffle (a nearly perfect
    separation, whose spread the fast sums cancel; ChatGPT review bo). When even the direct
    |d| and ``statistics.cohen_d`` disagree on whether the observed sides have spread, the
    test is unresolved: d is ``cohen_d``, p NaN (``_null_counts.resolves``). The d returned
    is ``statistics.cohen_d``. Whenever d is defined the shuffles' keys are drawn, resolved
    or not, so the generator ends where ``_tests`` skips it to."""
    d = cohen_d(treated, control)
    if not np.isfinite(d):
        return CellTest(float(d), np.nan, False)
    sums = CentredSums.of(treated, control)
    n, size = sums.n, sums.size
    small = n <= size - n
    treated_side, control_side = np.arange(n)[None, :], np.arange(n, size)[None, :]
    fast = float(sums.separations(treated_side if small else control_side, small)[0])
    direct = float(sums.direct(treated_side, control_side)[0])
    stable = not same_statistic(fast, direct)
    observed = direct if stable else fast
    unresolved = not resolves(observed, d)
    # A labelling only places the n smallest of its keys on the treated side, so a partition
    # finds them (the same keys and labellings as a sort; a block of any size draws the same
    # keys), and the control's sums are the totals less the treated's. The smaller side is
    # summed.
    block = max(1, 2_000_000 // size)
    extreme = 0
    for start in range(0, n_permutations, block):
        keys = rng.random((min(block, n_permutations - start), size))
        if unresolved:
            continue
        order = np.argpartition(keys, n - 1, axis=1)
        if stable:
            null = sums.direct(order[:, :n], order[:, n:])
        else:
            null = sums.separations(order[:, :n] if small else order[:, n:], small)
        extreme += count_extreme(null, observed)
    p = np.nan if unresolved else monte_carlo_p(extreme, n_permutations)
    return CellTest(float(d), p, unresolved)


__all__ = ["CellTest", "CentredSums", "cell_test"]
