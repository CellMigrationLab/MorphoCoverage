"""The cell-level randomization test (private; re-exported as ``contrast_cells.cell_test``)
and its sums: every labelling's |d| from the pooled observations, centred once, by fast
sums or directly (``_null_counts``: the direct computation wherever the fast sums' error bound
cannot certify a labelling's decision)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..statistics import cohen_d, monte_carlo_p, scaled_by_power_of_two
from ._null_counts import (
    Parts,
    count_extreme,
    direct_band,
    fast_band,
    magnitude,
    resolves,
    scored,
    separations,
    undecided,
)


@dataclass(frozen=True)
class CentredSums:
    """The pooled observations of a cell-level test multiplied by one power of two
    (``statistics.scaled_by_power_of_two``, d and the relative rules unchanged) and shifted
    to their centre (d unchanged), with their squares; zero spread is judged on the values as
    given, scaled the same way (``scale``), as ``cohen_d`` and the field-level test judge it
    (``_null_counts``).

    Centring removes the values' offset from the sums of squares, not the cancellation of a
    side's squares against its squared sum when a labelling separates its sides almost
    perfectly: ``separations`` (fast) can then read a nonzero spread as none, which
    ``direct`` (two passes) does not (``_null_counts``, ChatGPT review bo); ``fast_parts``
    carries the bound that says when (``_null_counts.fast_band``, review bs)."""

    centred: np.ndarray
    squared: np.ndarray
    n: int
    size: int
    scale: float

    @classmethod
    def of(cls, treated: np.ndarray, control: np.ndarray) -> CentredSums:
        """The sums of ``treated`` then ``control``, pooled, scaled and centred once."""
        (pooled,) = scaled_by_power_of_two(np.concatenate([treated, control]))
        centred = pooled - pooled.mean()
        return cls(centred, centred**2, len(treated), len(pooled), magnitude(pooled))

    def fast_parts(self, side: np.ndarray, small: bool) -> Parts:
        """The difference of means and pooled variance of each labelling whose summed side
        (treated when ``small``, else control) holds the positions of a row of ``side``, by
        fast sums, with their error bounds."""
        return self.parts_of(self.centred[side].sum(axis=1), self.squared[side].sum(axis=1), small)

    def parts_of(self, first: np.ndarray, first_squared: np.ndarray, small: bool) -> Parts:
        """``fast_parts`` from the sums over the summed side of each labelling, added up in any
        order (the bounds hold for every order)."""
        n, size = self.n, self.size
        total, total_squared = self.centred.sum(), self.squared.sum()
        if not small:
            first, first_squared = total - first, total_squared - first_squared
        second, second_squared = total - first, total_squared - first_squared
        pooled_var = (first_squared - first**2 / n + second_squared - second**2 / (size - n)) / (
            size - 2
        )
        difference = first / n - second / (size - n)
        absolute = float(np.abs(self.centred).sum())
        return fast_band(difference, pooled_var, (n, size - n), size, absolute, total_squared)

    def separations(self, side: np.ndarray, small: bool) -> np.ndarray:
        """The |d| of each labelling whose summed side (treated when ``small``, else
        control) holds the positions of a row of ``side``, by fast sums."""
        parts = self.fast_parts(side, small)
        return separations(parts.difference, parts.pooled, self.scale)

    def direct_parts(self, treated: np.ndarray, control: np.ndarray) -> Parts:
        """The difference of means and pooled variance of each labelling whose treated and
        control sides hold the positions of a row of ``treated`` and of ``control``, in two
        passes: each side's mean, then the squares of the deviations from it, so a nearly
        perfect separation keeps its spread; with their error bounds."""
        first, second = self.centred[treated], self.centred[control]
        mean_first, mean_second = first.mean(axis=1), second.mean(axis=1)
        within = ((first - mean_first[:, None]) ** 2).sum(axis=1)
        within += ((second - mean_second[:, None]) ** 2).sum(axis=1)
        top = float(np.abs(self.centred).max())
        return direct_band(mean_first - mean_second, within / (self.size - 2), self.size, top)

    def direct(self, treated: np.ndarray, control: np.ndarray) -> np.ndarray:
        """The |d| of each labelling, directly (``direct_parts``)."""
        parts = self.direct_parts(treated, control)
        return separations(parts.difference, parts.pooled, self.scale)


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
    The values are scaled by one power of two first (no overflow or underflow; d and the
    rules unchanged). The |d| the shuffles are compared with is the observed labelling's,
    computed directly (two passes); each shuffle is scored by the fast centred sums where
    their error bound certifies its decision, else directly (``_null_counts.scored``; ChatGPT
    reviews bo and bs). The test is unresolved, d ``cohen_d`` and p NaN, when the observed
    labelling's kind of result (finite or a perfect separation) is not certain within its
    error bound or disagrees with ``cohen_d`` (``_null_counts.resolves``), or when a shuffle
    stays undecided directly. Values the power of two cannot scale exactly (``2**1020``
    beside ``2**-1020``: ``_binary_scale.scaled_exactly``) lose at most ``2**-1021`` of the
    largest value each, far below the zero-spread and zero-mean thresholds (relative to the
    mean absolute value), the error bounds' rounding of every value and the tie allowance,
    so the p is the allowance's p (ChatGPT review bv, B2; the field-level test, whose field
    means can cancel, is where the loss mattered). The d returned is ``statistics.cohen_d``
    (exact rational arithmetic for such values). Values must be finite
    (missing values are dropped before the test). Whenever d is defined the shuffles' keys
    are drawn, resolved or not, so the generator ends where ``_tests`` skips it to."""
    treated, control = np.asarray(treated, dtype=float), np.asarray(control, dtype=float)
    if not (np.isfinite(treated).all() and np.isfinite(control).all()):
        raise ValueError("the cell-level test needs finite values; drop missing values first")
    d = cohen_d(treated, control)
    if not np.isfinite(d):
        return CellTest(float(d), np.nan, False)
    sums = CentredSums.of(treated, control)
    n, size = sums.n, sums.size
    small = n <= size - n
    observed, unresolved = _observed(sums, d)
    # A labelling only places the n smallest of its keys on the treated side, so a partition
    # finds them (the same keys and labellings as a sort; a block of any size draws the same
    # keys; a small one stays in the processor's cache), and the control's sums are the totals
    # less the treated's. The smaller side is summed.
    block = max(1, 250_000 // size)
    extreme = 0
    for start in range(0, n_permutations, block):
        keys = rng.random((min(block, n_permutations - start), size))
        if unresolved:
            continue
        order = np.argpartition(keys, n - 1, axis=1)
        fast = sums.fast_parts(order[:, :n] if small else order[:, n:], small)

        def again(mask: np.ndarray, order: np.ndarray = order) -> Parts:
            return sums.direct_parts(order[mask, :n], order[mask, n:])

        null, unsure = scored(fast, again, sums.scale, observed)
        unresolved = unsure
        extreme += count_extreme(null, observed)
    p = np.nan if unresolved else monte_carlo_p(extreme, n_permutations)
    return CellTest(float(d), p, unresolved)


# The keys drawn at once for several measurements: about 16 MB of them.
_TOGETHER_BLOCK = 2_000_000


def cell_tests(
    treated: np.ndarray, control: np.ndarray, n_permutations: int, rng: np.random.Generator
) -> list[CellTest]:
    """``cell_test`` of several measurements of the same number of observations (one a column), with
    the same shuffles: each column's result is that of ``cell_test`` with a copy of ``rng`` (but for
    values whose spread is at the limit of their rounding, where a tie can be read either way).

    The shuffles say nothing of the values, so each column's test is as valid as with shuffles of
    its own (as in Westfall and Young's tests of many measurements, which share them too). They are
    drawn once, and the sums of every column are one matrix product: a 0/1 row for each
    labelling, times the values and their squares."""
    both = np.concatenate([treated, control]).astype(float)
    if not np.isfinite(both).all():
        raise ValueError("the cell-level test needs finite values; drop missing values first")
    n, size = len(treated), len(both)
    small = n <= size - n
    tests = [_Column.of(both[:n, j], both[n:, j]) for j in range(both.shape[1])]
    open_ = [test for test in tests if test.sums is not None and not test.unresolved]
    if open_:
        values = np.column_stack([t.sums.centred for t in open_] + [t.sums.squared for t in open_])
        block = max(1, _TOGETHER_BLOCK // size)
        for start in range(0, n_permutations, block):
            keys = rng.random((min(block, n_permutations - start), size))
            on_treated = keys <= np.partition(keys, n - 1, axis=1)[:, n - 1 : n]
            summed = (on_treated if small else ~on_treated).astype(float) @ values
            for j, test in enumerate(open_):
                test.count(summed[:, j], summed[:, len(open_) + j], on_treated, small)
    return [test.result(n_permutations) for test in tests]


@dataclass
class _Column:
    """One measurement of ``cell_tests``: what ``cell_test`` holds while it counts."""

    d: float
    sums: CentredSums | None
    observed: float = np.nan
    unresolved: bool = False
    extreme: int = 0

    @classmethod
    def of(cls, treated: np.ndarray, control: np.ndarray) -> _Column:
        """The observed test of one measurement, before any shuffle."""
        d = float(cohen_d(treated, control))
        if not np.isfinite(d):
            return cls(d, None)
        sums = CentredSums.of(treated, control)
        return cls(d, sums, *_observed(sums, d))

    def count(
        self, first: np.ndarray, squared: np.ndarray, on_treated: np.ndarray, small: bool
    ) -> None:
        """Count the labellings of a block as extreme as the observed one, from their sums."""
        if self.unresolved:
            return

        def again(mask: np.ndarray) -> Parts:
            rows = on_treated[mask]
            held = [np.nonzero(side)[1].reshape(len(rows), -1) for side in (rows, ~rows)]
            return self.sums.direct_parts(*held)

        fast = self.sums.parts_of(first, squared, small)
        null, self.unresolved = scored(fast, again, self.sums.scale, self.observed)
        self.extreme += count_extreme(null, self.observed)

    def result(self, n_permutations: int) -> CellTest:
        """The test, once every shuffle is counted."""
        if self.sums is None:
            return CellTest(self.d, np.nan, False)
        p = np.nan if self.unresolved else monte_carlo_p(self.extreme, n_permutations)
        return CellTest(self.d, p, self.unresolved)


def _observed(sums: CentredSums, d: float) -> tuple[float, bool]:
    """The observed labelling's |d|, computed directly, and whether the test is unresolved for it
    (``cell_test``)."""
    n, size = sums.n, sums.size
    first = sums.direct_parts(np.arange(n)[None, :], np.arange(n, size)[None, :])
    observed = float(separations(first.difference, first.pooled, sums.scale)[0])
    return observed, bool(undecided(first, sums.scale)[0]) or not resolves(observed, d)


# Bit generators whose ``advance(k)`` moves past exactly the ``k`` doubles ``random`` would
# draw (one 64-bit output each; ChatGPT review bs): others draw and discard them.
_ADVANCES_BY_DOUBLE = (np.random.PCG64, np.random.PCG64DXSM)
_SKIP_BLOCK = 1_000_000


def skip_doubles(rng: np.random.Generator, count: int) -> None:
    """Move ``rng`` past ``count`` doubles of ``rng.random``: by ``advance`` for the PCG
    generators, whose every double is one step, else by drawing them in bounded blocks (the
    same state either way, never a guess of another generator's step)."""
    if isinstance(rng.bit_generator, _ADVANCES_BY_DOUBLE):
        rng.bit_generator.advance(count)
        return
    for start in range(0, count, _SKIP_BLOCK):
        rng.random(min(_SKIP_BLOCK, count - start))
