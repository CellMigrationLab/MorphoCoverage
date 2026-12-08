"""What the |d| randomization tests share (private): zero spread, ties and the p-value.

Three engines compute Cohen's d for many shuffled labellings at once, each vectorised in its
own way for speed: ``_units`` (field means or whole technical repeats, the condition
contrast and the feature ranking), ``contrast_cells.cell_randomization`` (the observations,
Plot&Stats) and ``_balanced`` (the median d over balanced draws). Their statistic is
computed once per labelling by sums, so it is not a call of ``statistics.cohen_d``; the
rules that decide what such a sum means are those of ``statistics``, which this module calls
(``statistics.spread_is_zero_at`` and ``statistics.mean_is_zero_at``, the vectorised forms of
``spread_is_zero`` and ``mean_is_zero``) and does not copy, so the three engines agree with
each other and with ``statistics``:

- a spread is zero when ``statistics.spread_is_zero_at`` says so: an SD at most
  ``RELATIVE_TOLERANCE`` of the values' mean absolute value (``zero_spread``), and a
  difference of means is zero as ``statistics.mean_is_zero_at`` says (``separations``, the
  vectorised ``_units.separation_d``: a perfect separation is an infinite |d|, equal means
  without spread undefined);
- two |d| tie within an allowance in d units, ``TIE_ABSOLUTE + TIE_RELATIVE * |observed d|``
  (both 1e-12): a shuffled statistic counts as extreme when it is at least the observed one
  less that allowance (``count_extreme``). The allowance is meant for the rounding of the
  engine's own arithmetic, not of the values' offset: each engine computes its observed
  statistic with the very code that computes every shuffled one (the same centred sums, or
  the direct computation below), so a shuffle that is the observed labelling, or its mirror,
  gives the observed |d| up to the order of a few sums. A shared arithmetic path is what
  makes that so; it is not a bound on the path's error, which the direct check below covers.
  The absolute part keeps a shuffled |d| of 0 a tie of an observed |d| that is rounding noise
  of 0 (as 0.2.0's absolute 1e-12 did); the relative part covers large |d|. Centring values
  with a large offset does lose digits, but it loses the same digits for every labelling,
  since the values are centred once, before any labelling is summed (ChatGPT review bl: the
  earlier allowance, scaled by the offset in units of the spread, reached a third of |d| on
  near-constant data and counted shuffles a third smaller as ties);
- ``B`` random labellings give ``(k + 1) / (B + 1)`` (``monte_carlo_p``), the observed
  labelling counted once among them.

The allowance is not a bound on every numerical error. The fast sums of the cell-level and
field-level tests (one pass over values centred once, a side's squares less its squared sum)
lose the within-side spread when a labelling separates its sides almost perfectly: centring
removes the values' offset, not the separation between the sides (ChatGPT review bo: sides
``[0, e]`` and ``[1, 1 + e]``, e = 2**-28, give a pooled variance of exactly 0 there and an
infinite |d|, while ``cohen_d`` is finite). Agreement of the two arithmetics on the observed
labelling alone does not certify the shuffles (ChatGPT review bs), so each engine now:

- multiplies its values by one power of two first (``statistics.scaled_by_power_of_two``):
  exact, and d and the relative zero-spread and zero-mean rules give the same result on the
  scaled values bit for bit, while no sum of squares overflows (values of 1e200 gave an
  infinite variance, read as zero spread, and p = 1 where the exact p is 2/924) or underflows
  (values of 1e-310);
- computes the observed labelling directly (two passes: each side's mean, then the squares
  of the deviations from it, ``direct``), with a bound on that arithmetic's error
  (``direct_band``);
- scores each shuffled labelling by its fast sums with a bound on their error
  (``fast_band``: worst-case bounds of the sums, in any order of summation), and recomputes
  directly every labelling whose decision that bound cannot certify (``undecided``: an
  undefined intermediate, a spread on either side of the zero-spread threshold, a difference
  of means on either side of the zero-mean threshold, or a |d| on either side of the observed
  |d| less the tie allowance); ``scored`` puts the two together. The direct computation is
  the reference arithmetic: its |d| is compared with the observed one within the allowance,
  which is meant for its rounding, as before.

The test is *unresolved* (``UNRESOLVED``) when the observed labelling's own kind of result
(finite, a perfect separation) is not certain within its direct band, when it disagrees with
the reported d (``resolves``: one finite, the other a perfect separation or undefined), or
when a shuffled labelling's kind of result stays undecided even directly: its p is NaN, a
status of its own, never a flat feature, never p = 1. The random keys are drawn whether the
test is resolved or not. An unresolved test stays in its correction family as a test that
rejects nothing (``in_family``, ``for_correction``: p = 1 for the correction only, its own p
and q NaN; owner decision 47), so withholding its p never makes the others pass more easily,
and the family's size, which sets the shuffles its tests are rerun with
(``contrast_cells.refined``), counts it.

These bounds are worst-case bounds on float64 arithmetic for values scaled into [0.5, 1);
they make the decisions of the fast sums those of the direct computation. The direct
computation's own rounding is what the tie allowance is for; a kind of result (zero spread or
not, zero difference or not) within its band is withheld (unresolved), not guessed. Nothing
here bounds an error made before the values reach the test (a field mean taken of values less
a centre, a value divided by a control mean): those are the test's data. The balanced test
(``_balanced``) is scaled the same way but has no unresolved status: a draw below its kept
0.2.0 variance floor reads as flat, a scope left to issue #677.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..statistics import RELATIVE_TOLERANCE, _scale, mean_is_zero_at, spread_is_zero_at

# The allowance of a tie between two |d|, in d units (ChatGPT review bl): absolute, so a
# shuffled |d| of 0 ties an observed |d| that is rounding noise of 0, and relative to the
# observed |d|. Proposed starting values, not a proven bound on every dataset.
TIE_ABSOLUTE = 1e-12
TIE_RELATIVE = 1e-12
# Why a test has no p although its d is defined (see the module): the reason its row says.
UNRESOLVED = (
    "numerically unresolved: the spread is at the zero-spread threshold of the values' level, "
    "or a shuffled |d| at the observed one, where the arithmetic cannot tell which side it is "
    "(no p; counted in the correction as a test that rejects nothing)"
)
# The unit roundoff's step: a float64 sum of k terms, in any order, is within
# (k - 1) * EPSILON / 2 of exact, relative to the sum of their absolute values (Higham).
EPSILON = float(np.finfo(float).eps)


def magnitude(values: np.ndarray) -> float:
    """The mean absolute value of the finite ``values``: the scale rounding is judged on,
    as in ``statistics.spread_is_zero`` and ``statistics.mean_is_zero``."""
    return _scale(values)


def zero_spread(sd: np.ndarray | float, scale: np.ndarray | float) -> np.ndarray:
    """Where an SD is zero up to rounding (``magnitude`` of the values as ``scale``):
    ``statistics.spread_is_zero_at``."""
    return spread_is_zero_at(sd, scale)


def separations(difference: np.ndarray, pooled: np.ndarray, scale: float) -> np.ndarray:
    """``|separation_d|`` from each labelling's difference of means and pooled variance:
    ``|difference| / sqrt(pooled)``; with zero spread (``zero_spread``), ``inf`` when the
    means differ beyond rounding and NaN when they do not (a constant feature is never
    separated). A pooled variance that rounding left just below 0 is zero."""
    sd = np.sqrt(np.maximum(pooled, 0.0))
    # fallback: zero spread gives inf or NaN, replaced just below by the rule of separation_d
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.abs(difference / sd)
    same = mean_is_zero_at(difference, scale)
    return np.where(zero_spread(sd, scale), np.where(same, np.nan, np.inf), d)


def count_extreme(statistic: np.ndarray, observed: float, undefined_extreme: bool = False) -> int:
    """How many ``statistic`` values are at least as extreme as ``observed`` (both |d|).

    Ties count, also when rounding put them just below: a statistic counts when it is at
    least ``observed - (TIE_ABSOLUTE + TIE_RELATIVE * observed)``. An infinite statistic is
    at least any finite observed one, and equals an infinite observed one (a perfect
    separation counts only a perfect separation then). An undefined (NaN) statistic counts
    only with ``undefined_extreme`` (the balanced test's conservative reading of a labelling
    whose every draw has zero spread); an undefined observed statistic is each engine's to
    refuse before counting.
    """
    statistic = np.asarray(statistic, dtype=float)
    hit = statistic == observed
    if np.isfinite(observed):
        hit |= statistic >= observed - allowance(observed)
    if undefined_extreme:
        hit |= np.isnan(statistic)
    return int(np.count_nonzero(hit))


def same_statistic(fast: float, direct: float) -> bool:
    """Whether the fast sums and the direct computation give one observed |d| (see the
    module): both undefined, both a perfect separation, or finite and within the tie
    allowance of each other."""
    if np.isnan(fast) or np.isnan(direct):
        return bool(np.isnan(fast) and np.isnan(direct))
    if np.isinf(fast) or np.isinf(direct):
        return bool(fast == direct)
    return bool(abs(fast - direct) <= allowance(direct))


def resolves(observed: float, canonical: float) -> bool:
    """Whether a test's observed |d| and its reported d (``statistics.cohen_d`` or
    ``_units.separation_d``) agree on the kind of result: both finite, or both a perfect
    separation. A disagreement means the spread is at the rounding of the values: the test
    is ``UNRESOLVED``."""
    observed, canonical = abs(observed), abs(canonical)
    if np.isfinite(observed) and np.isfinite(canonical):
        return True
    return bool(np.isinf(observed) and np.isinf(canonical))


def allowance(observed: float) -> float:
    """The tie allowance in d units at an observed |d| (see the module)."""
    return TIE_ABSOLUTE + TIE_RELATIVE * observed


class Parts(NamedTuple):
    """Each labelling's difference of means and pooled variance, with bounds on the absolute
    error of each (``fast_band``, ``direct_band``)."""

    difference: np.ndarray
    pooled: np.ndarray
    difference_error: np.ndarray
    pooled_error: np.ndarray


def sum_error(terms: int) -> float:
    """A bound on the error of a float64 sum of ``terms`` values in any order, relative to
    the sum of their absolute values: ``(terms + 8) * EPSILON``, room left for the few
    operations around the sum."""
    return (int(terms) + 8) * EPSILON


def fast_band(
    difference: np.ndarray,
    pooled: np.ndarray,
    sizes: tuple[np.ndarray | int, np.ndarray | int],
    terms: int,
    absolute: float,
    squares: float,
) -> Parts:
    """Bounds on the fast sums' errors: a side's sum and sum of squares taken over at most
    ``terms`` values (``absolute``: the sum of the centred values' absolute values,
    ``squares``: of their squares, bounds of every side's sums), its squared sum over its
    size subtracted from its sum of squares, the two sides' sizes ``sizes``. The cancellation
    of that subtraction is what the bound measures: a labelling whose pooled variance is
    small beside ``squares`` gets a wide band."""
    gamma = 2 * sum_error(terms)
    first, second = (np.asarray(n, dtype=float) for n in sizes)
    inverse = 1 / first + 1 / second
    side = gamma * absolute
    numerator = (
        3 * gamma * squares
        + (2 * absolute * side + side**2 + EPSILON * absolute**2) * inverse
        + 4 * EPSILON * np.abs(pooled) * (first + second)
    )
    return Parts(
        difference,
        pooled,
        side * inverse + 2 * EPSILON * np.abs(difference),
        numerator / (first + second - 2) + 2 * EPSILON * np.abs(pooled),
    )


def direct_band(difference: np.ndarray, pooled: np.ndarray, size: int, top: float) -> Parts:
    """Bounds on the direct computation's errors: ``size`` values in all, ``top`` their
    largest absolute value. Each deviation from a side's mean is within ``(size + 10) *
    EPSILON * top`` of exact, and the sum of their squares within the bound of that
    perturbation and of the sum itself."""
    deviation = (size + 10) * EPSILON * top
    within = np.maximum(np.asarray(pooled, dtype=float), 0.0) * (size - 2)
    error = 2 * np.sqrt(size * within) * deviation + size * deviation**2 + sum_error(size) * within
    return Parts(
        difference,
        pooled,
        2 * deviation + 2 * EPSILON * np.abs(difference),
        error / (size - 2) + 2 * EPSILON * np.abs(pooled),
    )


def undecided(parts: Parts, scale: float, observed: float | None = None) -> np.ndarray:
    """Where the error bounds of ``parts`` cannot certify the decision taken from them (see
    the module): an undefined intermediate; a spread whose bounds straddle the zero-spread
    threshold (``RELATIVE_TOLERANCE * scale``); with no spread for certain, a difference of
    means whose bounds straddle the zero-mean threshold; and, given a finite ``observed``
    |d|, a |d| whose bounds straddle ``observed - allowance(observed)``. With no
    ``observed``, the kind of result alone (perfect separation, undefined, finite)."""
    difference = np.abs(np.asarray(parts.difference, dtype=float))
    pooled = np.asarray(parts.pooled, dtype=float)
    bad = ~np.isfinite(difference) | ~np.isfinite(pooled)
    bad |= ~np.isfinite(parts.difference_error) | ~np.isfinite(parts.pooled_error)
    threshold = RELATIVE_TOLERANCE * scale
    # fallback: undefined intermediates are flagged by bad above; these only bound the rest
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        low_sd = np.sqrt(np.maximum(pooled - parts.pooled_error, 0.0))
        high_sd = np.sqrt(np.maximum(pooled + parts.pooled_error, 0.0))
        low_difference = np.maximum(difference - parts.difference_error, 0.0)
        high_difference = difference + parts.difference_error
        surely_flat = high_sd <= threshold
        unsure = bad | ((low_sd <= threshold) & ~surely_flat)
        unsure |= surely_flat & (low_difference <= threshold) & (high_difference > threshold)
        if observed is not None and np.isfinite(observed):
            limit = observed - allowance(observed)
            low_d = low_difference / high_sd
            high_d = np.where(low_sd > 0, high_difference / low_sd, np.inf)
            unsure |= ~surely_flat & (low_d < limit) & (high_d >= limit)
    return unsure


def scored(
    fast: Parts,
    direct: Callable[[np.ndarray], Parts],
    scale: float,
    observed: float,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Each labelling's |d| (``separations``) from its ``fast`` parts where their bounds
    certify its decision against ``observed``, else from ``direct(mask)``, the direct parts
    of the labellings ``mask`` marks; and whether a labelling's kind of result (perfect
    separation, undefined, finite) stays undecided even directly (the test is then
    ``UNRESOLVED``). ``valid``: the labellings that have a statistic at
    all (both sides of at least two), the others left as they are."""
    null = separations(fast.difference, fast.pooled, scale)
    unsure = undecided(fast, scale, observed)
    if valid is not None:
        unsure &= valid
    if not unsure.any():
        return null, False
    again = direct(unsure)
    null[unsure] = separations(again.difference, again.pooled, scale)
    # The direct computation is the reference arithmetic, whose rounding the tie allowance
    # absorbs: only the kind of its result (perfect separation, undefined, finite) must be
    # certain.
    return null, bool(undecided(again, scale).any())


def in_family(p_values: np.ndarray, unresolved: np.ndarray) -> np.ndarray:
    """The one family mask (ChatGPT review bs): the tests a correction family holds, those
    with a p and the unresolved ones (owner decision 47). Tests not run (no spread, too few
    units, out of reach, a control that pools other repeats) are not in it. Every family
    size, correction and floor reads this mask, through ``for_correction``."""
    return np.isfinite(np.asarray(p_values, dtype=float)) | np.asarray(unresolved, dtype=bool)


def family_rows(table: pd.DataFrame, p_column: str) -> pd.Series:
    """``in_family`` over a table's rows: those with a ``p_column`` and those whose
    ``status`` is ``UNRESOLVED``. Every sentence that sizes a family (the contrast's
    Bonferroni count, the ranking's and the discovery's tests and floors) counts these rows,
    as the correction does (ChatGPT review bs)."""
    if table.empty:
        return pd.Series(False, index=table.index, dtype=bool)
    status = table["status"] if "status" in table else pd.Series("", index=table.index)
    mask = in_family(table[p_column].to_numpy(dtype=float), (status == UNRESOLVED).to_numpy())
    return pd.Series(mask, index=table.index, dtype=bool)


def for_correction(p_values: np.ndarray, unresolved: np.ndarray) -> np.ndarray:
    """The p-values a correction family reads (see the module): an unresolved test's p as 1,
    a test that rejects nothing, so it keeps its place in the family."""
    p = np.asarray(p_values, dtype=float).copy()
    p[np.asarray(unresolved, dtype=bool)] = 1.0
    return p


def monte_carlo_p(extreme: int, n_permutations: int) -> float:
    """``(extreme + 1) / (n_permutations + 1)``: the p of ``n_permutations`` random
    labellings, the observed one counted among them."""
    return (extreme + 1) / (n_permutations + 1)


__all__ = [
    "TIE_ABSOLUTE",
    "TIE_RELATIVE",
    "UNRESOLVED",
    "Parts",
    "allowance",
    "count_extreme",
    "direct_band",
    "family_rows",
    "fast_band",
    "for_correction",
    "in_family",
    "magnitude",
    "monte_carlo_p",
    "resolves",
    "same_statistic",
    "scored",
    "separations",
    "sum_error",
    "undecided",
    "zero_spread",
]
