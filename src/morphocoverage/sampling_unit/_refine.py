"""The rerun of the low p-values with the shuffles their family needs (``contrast_cells``'
module text, "More permutations where the correction needs them"): ``permutations_for``,
and ``refined`` (``contrast_cells`` gives both), which also flags the tests the rerun
leaves numerically unresolved (review of #681).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from .._parallel import map_units
from .._progress import stage, steps
from .._wording import count
from ..statistics import ALPHA
from ._cell_sums import cell_test
from ._null_counts import for_correction

# A treated and a control sample a randomization p can be rerun on; a test is rerun on its
# samples (the mean p over them) or, balanced, by its own rerun(B, rng).
Pair = tuple[np.ndarray, np.ndarray]
Retest = list[Pair] | Callable[[int, np.random.Generator], float]


def permutations_for(family_size: int, default: int, alpha: float = ALPHA) -> int:
    """The shuffles a test of a family of ``family_size`` is rerun with when its p is at most
    ``alpha``: enough that the smallest q, ``K / (B + 1)``, is below ``alpha``, and never
    fewer than ``default`` (see the module)."""
    return max(int(default), int(np.ceil(family_size / alpha)))


def _rerun(retest: Retest, count: int, rng: np.random.Generator) -> tuple[float, bool]:
    """One test's p over ``count`` shuffles and whether the rerun left it numerically
    unresolved (``cell_test``; ``refined``). A balanced rerun has no unresolved status
    (#677)."""
    if callable(retest):
        return float(retest(count, rng)), False
    tests = [cell_test(t, c, count, rng) for t, c in retest]
    if any(test.unresolved for test in tests):
        return np.nan, True
    return float(np.mean([test.p for test in tests])), False


def refined(
    p_values: pd.Series,
    family: pd.Series,
    used: pd.Series,
    retests: Mapping[Any, Retest],
    rng_for: Callable[[Any], np.random.Generator],
    alpha: float = ALPHA,
    n_jobs: int = 1,
    unresolved: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The p-values once every test at ``p <= alpha`` whose family needs more shuffles than
    it ``used`` is rerun on its ``retests`` (samples: the mean p over them; a balanced
    test's ``rerun(B, rng)``: its p over ``B`` labellings), and the shuffles behind each p
    (NaN without one). ``rng_for(index)`` seeds the rerun of the test at ``index`` from its
    identity (see the module), so ``n_jobs`` worker processes give the same p-values.

    A family's size counts its ``unresolved`` tests (``_null_counts.in_family``, the one
    family mask the correction reads too; ChatGPT review bs), so withholding a p never
    lowers the shuffles the others are rerun with; an unresolved test itself is never rerun
    (its p stays NaN here). A test the rerun at the larger number of shuffles leaves
    numerically unresolved has a NaN p, and its flag in ``unresolved`` (a boolean array, when
    given: a writable boolean ``numpy`` array, one flag a test, refused otherwise) is set in
    place, so the caller keeps it in its family as p = 1 (review of #681). Such a test has
    no shuffles behind its p (NaN), as one unresolved at the first count.

    The flags must be consistent with the p-values (ChatGPT review bv, B1): one element per
    test, none sharing memory with another (a zero-stride view, whose one flag would mark
    every test, is refused), and no flagged test with a finite p (``ValueError``: such a
    test is neither rerun nor passed as resolved). Without the array, a rerun that leaves a
    test unresolved raises ``ValueError`` rather than return a NaN p that reads as no test."""
    if unresolved is not None and not _flag_array(unresolved, len(p_values)):
        raise ValueError(
            "refined's unresolved is a writable boolean array, one flag a test, its elements "
            "not sharing memory"
        )
    flags = np.zeros(len(p_values), dtype=bool) if unresolved is None else unresolved
    if np.isfinite(p_values.to_numpy(dtype=float)[flags]).any():
        raise ValueError(
            "a test flagged unresolved has a finite p: an unresolved test has no p (refined)"
        )
    members = pd.Series(for_correction(p_values.to_numpy(dtype=float), flags), p_values.index)
    sizes = np.ones(len(members), dtype=int)  # no correction (owner, 28 December 2026)
    values = p_values.to_numpy(dtype=float).copy()
    counts = np.where(np.isfinite(values), used.to_numpy(dtype=float), np.nan)
    rerun: dict[int, tuple[Retest, int, np.random.Generator]] = {}
    for position, index in enumerate(p_values.index):
        pairs = retests.get(index)
        if not pairs or not values[position] <= alpha:
            continue
        needed = permutations_for(int(sizes[position]), int(counts[position]), alpha)
        if needed > counts[position]:
            rerun[position] = (pairs, needed, rng_for(index))
    if rerun:
        stage(f"{count(len(rerun), 'low p-value')} worked out again with more shuffles")
    done = steps("test", len(rerun))
    results = map_units(_rerun, list(rerun.values()), n_jobs, done=done)
    for position, (value, lost) in zip(rerun, results, strict=True):
        values[position], counts[position] = value, rerun[position][1]
        if lost:
            # No p at the larger count: no shuffles behind it (as unresolved at the first
            # count), and the test keeps its family place.
            counts[position] = np.nan
            if unresolved is None:
                raise ValueError(
                    "a rerun left a test numerically unresolved: pass refined an unresolved "
                    "array to keep its status"
                )
            unresolved[position] = True
    return values, counts


def _flag_array(flags: object, size: int) -> bool:
    """Whether ``flags`` is a writable one-dimensional boolean array of ``size`` flags whose
    elements do not overlap (a stride of at least one element; ChatGPT review bv, B1)."""
    return (
        isinstance(flags, np.ndarray)
        and flags.dtype == bool
        and flags.shape == (size,)
        and flags.flags.writeable
        and (size <= 1 or abs(flags.strides[0]) >= flags.itemsize)
    )
