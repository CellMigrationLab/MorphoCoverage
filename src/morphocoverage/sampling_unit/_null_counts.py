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
- two |d| tie within a relative tolerance that grows with the values' offset in units of
  their spread (``tie_tolerance``), since centring values with a large offset loses that many
  digits; a statistic counts as extreme when it is at least the observed one less that
  tolerance (``count_extreme``);
- ``B`` random labellings give ``(k + 1) / (B + 1)`` (``monte_carlo_p``), the observed
  labelling counted once among them.
"""

from __future__ import annotations

import numpy as np

from ..statistics import RELATIVE_TOLERANCE, _scale, mean_is_zero_at, spread_is_zero_at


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


def tie_tolerance(values: np.ndarray) -> float:
    """The relative tolerance of a tie between two |d|: ``RELATIVE_TOLERANCE`` scaled by
    how far the ``values`` sit from zero in units of their spread (``max(1, |mean| / SD)``),
    since centring values with a large offset loses that many digits."""
    values = np.asarray(values, dtype=float)
    spread = float(np.std(values))
    ratio = float(np.mean(np.abs(values))) / spread if spread > 0 else 1.0
    return RELATIVE_TOLERANCE * max(1.0, ratio)


def count_extreme(
    statistic: np.ndarray, observed: float, tolerance: float, undefined_extreme: bool = False
) -> int:
    """How many ``statistic`` values are at least as extreme as ``observed`` (both |d|).

    Ties count, also when rounding put them just below (by ``tolerance``, relative), and an
    infinite statistic equals an infinite observed one. An undefined (NaN) statistic counts
    only with ``undefined_extreme`` (the balanced test's conservative reading of a labelling
    whose every draw has zero spread).
    """
    statistic = np.asarray(statistic, dtype=float)
    hit = statistic == observed
    if np.isfinite(observed):
        hit |= statistic >= observed - tolerance * observed
    if undefined_extreme:
        hit |= np.isnan(statistic)
    return int(np.count_nonzero(hit))


def monte_carlo_p(extreme: int, n_permutations: int) -> float:
    """``(extreme + 1) / (n_permutations + 1)``: the p of ``n_permutations`` random
    labellings, the observed one counted among them."""
    return (extreme + 1) / (n_permutations + 1)


__all__ = [
    "count_extreme",
    "magnitude",
    "monte_carlo_p",
    "separations",
    "tie_tolerance",
    "zero_spread",
]
