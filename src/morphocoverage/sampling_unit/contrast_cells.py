"""The cell-level randomization test (Plot&Stats), balanced when the repeats are not.

The lab's Plot&Stats test compares every observation of a condition with every
observation of the control, pooled as provided (all repeats together): Cohen's
d on the observations, with a randomization test that shuffles the condition
labels over the observations (``n_permutations``, ``(extreme + 1) / (n + 1)``; not
corrected for the number of tests, owner, 28 December 2026). It asks whether these wells differ,
and it is the only test that responds with one or two biological repeats. A test as provided
whose control pools repeats the condition was not imaged in is ``withheld``: its p is
kept in the table, never reported (owner, 2026-10-05).

Every number is given on the raw values and on the **normalised** values: each
value divided by the mean of the control of its own repeat (the control's
values by their own repeat's mean too), so a scale that both wells of a repeat
share (a staining or imaging batch) is removed. Cohen's d within one repeat is
unchanged by it; pooled over repeats it is not. The normalised version needs a
control mean ``normalize`` accepts in every repeat (defined, positive and not zero up to
rounding, ``normalize.control_mean_refusal``) and a feature without negative values
(``_repeat_statistics.has_negative``: the raw values are read then; owner, 29 December 2026); NaN
otherwise.

**The balance check.** A condition is *unbalanced* when, on its side or the
control's, the repeat with the most observations holds more than
``IMBALANCE`` (25%) more than the one with the fewest, or when the control is
pooled from repeats the condition was not imaged in. Then one repeat weighs
more than the others in the pooled test and its d, and the report gives, next
to the test as provided, a **balanced** version: each condition against the
control of its own repeats only, as one permutation test (owner, 2026-10-05; before, the
median p over the draws, which is not the p of one test). Its statistic, ``d_balanced``,
is the median Cohen's d over ``BALANCED_DRAWS`` draws, each taking the same number of
observations from every one of those repeats (the fewest any repeat holds, the
condition's and the control's separately), so every repeat weighs the same; across the
draws every observation is used. Its null shuffles the condition and control labels
within each repeat, ``BALANCED_PERMUTATIONS`` times, and computes the same statistic, on
the same draws (the same positions in each repeat), for each labelling:
``p = (extreme + 1) / (B + 1)``. Given the draws, the statistic is a
fixed function of the labels, so the p is calibrated when the observations of the condition
and the control of a repeat are exchangeable (``tests/test_contrast_cells.py`` simulates
it). Normalised, each labelling divides a repeat by the mean of its control as labelled.
When every repeat holds the fewest on both sides, one draw holds every observation and the
test is a permutation test stratified by repeat. SciPy's ``permutation_test`` is not used:
it does not shuffle within strata. Every labelling's statistic is computed at once, by
matrix products (``_balanced``).

Balancing down to a repeat that holds very few observations would leave little
of the others in each draw. A repeat holding fewer than ``SPARSE`` (a quarter) of the median
repeat on its side, or fewer than ``MIN_BALANCED`` observations, is *sparse*
(``sparse_repeats``). No repeat is left out (owner, 28 December 2026: "provide and warn"):
with a sparse repeat there is no balanced test, every observation is used as provided, and the
report warns (``_unequal_words.unequal_words``). A test that is not balanced compares the
condition with the control of its own repeats (``_balance``).

It is not run with too few values (``_too_few``; owner, 2026-12-22, #788).

It compares the observations themselves. When the difference varies
between repeats by ``s`` observation SDs (the variation between repeats that
``repeat_plan`` estimates, ``between_sd``), the variance of the mean difference
is ``k = 1 + n s^2 / 2`` times what the test assumes (``n`` observations per
well; with repeats holding different numbers, the effective
``n = sum(n_r^2) / sum(n_r)``, each repeat weighted by its own share, the mean
of the two sides: ``effective_per_well``), so without an effect it gives
p <= alpha in about
``2 * P(Z > z_alpha/2 / sqrt(k))`` of experiments (``chance_without_effect``).
In ``data/simulations/test_choice.py`` this matched the simulated rate of
the test on values normalised to each repeat's control within a few points
(16% and 37% at s = 0.25 and 0.5 with 30 cells, against 15-17% and 32-36%),
and in ``data/simulations/unbalanced.py`` within 1-2 points with one repeat
holding 2 to 8 times the cells of the others (it rises from 16% to 46% at
s = 0.25 while the effective ``n`` grows). The balanced test is given the
chance at the observations per repeat it keeps (``chance_balanced_*``): with
``unbalanced.py``'s generator at s = 0.25 it gave 15-19% against 16% (normalised, 500
experiments a setting, 2026-10-05).
A control pooled from repeats the condition was not imaged in adds to it
(22% against 16%, normalised), which the balanced test, against the control
of the condition's own repeats, removes;
on raw values the rate is at or below it (shifts that both wells of a repeat
share add noise that holds it down), so there it is an upper bound. With one
repeat, ``s`` is unknown and the chance is given for ``TYPICAL_BETWEEN``
(0.25-0.5, the range in the lab datasets). Fields holding
several observations add to it (their own design effect), which this does not
count.
"""

from __future__ import annotations

import copy
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._binary_scale import stable_mean
from .._report_text import section
from .._too_few import repeats_compared, too_few_values, untested
from ..normalize import control_mean_refusal
from ..statistics import ALPHA, cohen_d, scaled_by_power_of_two
from ._balanced import BalancedDesign
from ._cell_chance import (
    TYPICAL_BETWEEN,
    _chance_columns,
    chance_without_effect,
    effective_per_well,
)
from ._cell_sums import CellTest, cell_test, skip_doubles
from ._experiments import experiments
from ._null_counts import UNRESOLVED

TEXT = section("tests").normalised

# Balanced resamples per condition, and the shuffles of the randomization test in each.
BALANCED_DRAWS = 100
BALANCED_PERMUTATIONS = 999
# Most over fewest observations per repeat beyond which a side is unbalanced (25% more).
IMBALANCE = 1.25
# A repeat holding less than this share of the median repeat on its side, or fewer than
# MIN_BALANCED observations, is too small to balance to.
SPARSE = 0.25
MIN_BALANCED = 5
CELL_COLUMNS = [
    "condition",
    "control_condition",
    "observations",
    "control_observations",
    "d_cells",
    "p_cells",
    "d_cells_normalised",
    "p_cells_normalised",
    "repeats",
    "spread",
    "other_control_repeats",
    "withheld",
    "control_shift",
    "unbalanced",
    "sparse_repeats",
    "balanced_repeats",
    "balanced_cells",
    "balanced_control_cells",
    "d_balanced",
    "p_balanced",
    "d_balanced_normalised",
    "p_balanced_normalised",
    "per_well",
    "between_sd",
    "chance_low",
    "chance_high",
    "chance_balanced_low",
    "chance_balanced_high",
    "experiment",
    "permutations",
    "balanced_permutations",
    "unresolved",
    "too_few_values",
]


def cell_randomization(
    treated: np.ndarray, control: np.ndarray, n_permutations: int, rng: np.random.Generator
) -> tuple[float, float]:
    """``(d, p)``: Cohen's d on the observations and the randomization p over them
    (``cell_test``, whose ``unresolved`` says why a p is NaN while d is defined)."""
    test = cell_test(treated, control, n_permutations, rng)
    return test.d, test.p


def balanced_draws(
    treated: list[np.ndarray],
    control: list[np.ndarray],
    rng: np.random.Generator,
    normalise: bool = False,
) -> tuple[float, float, int, int]:
    """``(d, p, cells, control cells)`` of the balanced permutation test: d the median
    over ``BALANCED_DRAWS`` draws taking the same number of observations from every repeat (the
    fewest any repeat holds), p over ``BALANCED_PERMUTATIONS`` labellings shuffled within each
    repeat (see the module); NaN when a repeat holds fewer than 2 on a side.
    ``normalise`` divides each repeat by the mean of its control, as labelled in each labelling
    (see the module). Values must be finite (``ValueError`` otherwise; missing values are
    dropped before the test)."""
    if not all(np.isfinite(np.asarray(x, dtype=float)).all() for x in [*treated, *control]):
        raise ValueError("the balanced test needs finite values; drop missing values first")
    per_t, per_c = min(len(t) for t in treated), min(len(c) for c in control)
    if per_t < 2 or per_c < 2:
        return np.nan, np.nan, per_t, per_c
    pools = [np.concatenate([t, c]) for t, c in zip(treated, control, strict=True)]
    # One power of two: the same d and rules, no overflow or underflow (review bs). No
    # unresolved status: a draw below the kept 0.2.0 floor reads as flat (#677).
    pools = list(scaled_by_power_of_two(*pools))
    # One set of draws for the observed labelling and every shuffled one: given the draws,
    # the statistic is a fixed function of the labels, so the shuffles test it exactly.
    design, taken = BalancedDesign.of(
        pools, [len(t) for t in treated], BALANCED_DRAWS, rng, normalise
    )
    observed = design.observed(taken)
    p = design.p_value(observed, BALANCED_PERMUTATIONS, rng, taken)
    return observed, p, per_t, per_c


def sparse(sizes: dict[Any, int]) -> list[Any]:
    """The repeats too small to balance to (see the module): fewer than ``SPARSE`` of the
    median repeat's observations, or fewer than ``MIN_BALANCED``. Against the median, not the
    largest: one repeat holding many more observations than the others leaves them all
    ordinary (``data/simulations/unbalanced.py``, 240/30/30 cells)."""
    typical = float(np.median(list(sizes.values())))
    return [r for r, n in sizes.items() if n < SPARSE * typical or n < MIN_BALANCED]


def few_repeats(
    sizes: dict[Any, int], control_sizes: dict[Any, int]
) -> tuple[dict[Any, int], dict[Any, int]]:
    """The sparse repeats of a condition and of its control with their observations, to warn of
    beside the result; none when every repeat is sparse, so that no repeat stands out."""
    few = tuple({r: n[r] for r in sparse(n)} for n in (sizes, control_sizes))
    return ({}, {}) if len({r for side in few for r in side}) == len(sizes) else few


def normalisation_refusal(
    values: dict[Any, np.ndarray], controls: dict[Any, np.ndarray]
) -> str | None:
    """Why ``values`` are not normalised to each repeat's control mean, or ``None`` when they
    are (``normalised``): a control mean ``normalize`` refuses (``control_mean_refusal``:
    undefined, zero up to rounding or negative; no fold change), or a quotient beyond
    float64 (values too far above their control's mean: 1e10 over 1e-300), which no test can
    read. The control mean is ``_binary_scale.stable_mean``: two control values of 1e308 have
    the mean 1e308, not an overflow (ChatGPT review bv, B2)."""
    means = {repeat: stable_mean(controls[repeat]) for repeat in values}
    for repeat in values:
        reason = control_mean_refusal(means[repeat], controls[repeat])
        if reason:
            return TEXT["control mean"].format(repeat=repeat, reason=reason)
    for repeat, x in values.items():
        # fallback: an overflowing quotient is reported as the reason, never a fold change
        with np.errstate(over="ignore"):
            if not np.isfinite(x / means[repeat]).all():
                return TEXT["too large"].format(repeat=repeat)
    return None


def normalised(
    values: dict[Any, np.ndarray], controls: dict[Any, np.ndarray]
) -> dict[Any, np.ndarray] | None:
    """Each repeat's values divided by the mean of that repeat's control (``stable_mean``);
    ``None`` when ``normalisation_refusal`` gives a reason (a control mean ``normalize``
    refuses, or a quotient beyond float64), so the values are not normalised rather than the
    table refused (review of #681)."""
    if normalisation_refusal(values, controls) is not None:
        return None
    return {repeat: x / stable_mean(controls[repeat]) for repeat, x in values.items()}


def _tests(
    by_t: dict[Any, np.ndarray],
    by_c: dict[Any, np.ndarray],
    every_control: dict[Any, np.ndarray],
    kept: list[Any],
    scale: bool,
    n_permutations: int,
    rng: np.random.Generator,
    balanced_first: bool = False,
) -> tuple[float, float, float, float, int, int, bool]:
    """``(d, p, d balanced, p balanced, cells, control cells, unresolved)`` on raw values or,
    with ``scale``, normalised ones: every observation pooled, and the balanced permutation
    test over the ``kept`` repeats (none when empty), which normalises each labelling
    itself; ``unresolved``: the test as provided is numerically unresolved
    (``cell_test``). ``balanced_first``: the test as provided only when the balanced test
    gives no p (NaN otherwise), as ``trusted_test`` reads them."""
    pooled_sides = (by_t, every_control)
    if scale:
        pooled_sides = normalised(by_t, every_control), normalised(every_control, every_control)
    treated = np.concatenate(list(pooled_sides[0].values()))
    control = np.concatenate(list(pooled_sides[1].values()))
    later, unresolved = None, False
    if kept and balanced_first:
        # The keys of the test as provided are skipped rather than drawn (one double each), so
        # the balanced test draws what it drew after them; that test runs later from a copy.
        later = copy.deepcopy(rng)
        if np.isfinite(cohen_d(treated, control)):
            skip_doubles(rng, n_permutations * (len(treated) + len(control)))
        d = p = np.nan
    else:
        d, p, unresolved = cell_test(treated, control, n_permutations, rng)
    per_t = min(len(x) for x in by_t.values())
    per_c = min(len(x) for x in by_c.values())
    d_bal = p_bal = np.nan
    if kept:
        d_bal, p_bal, per_t, per_c = balanced_draws(
            [by_t[r] for r in kept], [by_c[r] for r in kept], rng, scale
        )
    if later is not None and not np.isfinite(p_bal):
        d, p, unresolved = cell_test(treated, control, n_permutations, later)
    return d, p, d_bal, p_bal, per_t, per_c, unresolved


def _normalisable(by_t: dict, by_c: dict, every: dict) -> bool:
    """Whether every value can be divided by the mean of its repeat's control."""
    return all(normalised(x, every) is not None for x in (by_t, by_c, every))


def provided_sides(
    by_t: dict[Any, np.ndarray],
    by_c: dict[Any, np.ndarray],
    every: dict[Any, np.ndarray],
    held: tuple[list[int], list[int]] | None = None,
    signed: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The two sides of the test as provided that ``trusted_test`` makes of these values, or None
    when it makes none or the balanced one first: so that many measurements can be tested with
    the same shuffles (``_cell_sums.cell_tests``)."""
    if too_few_values(by_t, by_c, held):
        return None
    check = _balance(by_t, by_c, every)
    if check.kept:
        return None
    sides = by_t, check.every
    if not signed and _normalisable(by_t, by_c, check.every):
        sides = normalised(by_t, check.every), normalised(check.every, check.every)
    return tuple(np.concatenate(list(side.values())) for side in sides)


def trusted_test(
    by_t: dict[Any, np.ndarray],
    by_c: dict[Any, np.ndarray],
    every: dict[Any, np.ndarray],
    n_permutations: int,
    rng: np.random.Generator,
    held: tuple[list[int], list[int]] | None = None,
    signed: bool = False,
    made: CellTest | None = None,
) -> dict[str, Any]:
    """The cell-level test in the version the readings trust most (``reading_text``): on
    values normalised to each repeat's control when every control mean is positive and the
    feature has no negative value (``signed``: ``_repeat_statistics.has_negative``), and
    balanced over the repeats when the condition is unbalanced and none is sparse (``_balance``,
    as ``cell_table``); otherwise as provided, against the control of its own repeats. ``d``,
    ``p``, whether the values were ``normalised`` and the test ``balanced``, whether it is
    ``unresolved`` (``cell_test``: d defined, p NaN, never a test without spread), the
    observations it used and the sparse repeats of each side (``few``). Not run (``too_few``)
    below the limits of ``too_few_values`` (which reads ``held``). ``made``: the test as
    provided, when it was made already on ``provided_sides``."""
    if too_few_values(by_t, by_c, held):
        return untested(by_t, every)
    check = _balance(by_t, by_c, every)
    every, kept = check.every, check.kept
    scale = not signed and _normalisable(by_t, by_c, every)
    if made is not None and not kept:
        d, p, unresolved = made
        d_bal, p_bal, per_t, per_c = np.nan, np.nan, 0, 0
    else:
        d, p, d_bal, p_bal, per_t, per_c, unresolved = _tests(
            by_t, by_c, every, kept, scale, n_permutations, rng, balanced_first=True
        )
    balanced = bool(kept) and bool(np.isfinite(p_bal))
    if balanced:
        unresolved = False
    if not balanced and check.others:
        d = p = np.nan
        unresolved = False
    return {
        "d": d_bal if balanced else d,
        "p": p_bal if balanced else p,
        "normalised": scale,
        "balanced": balanced,
        "unresolved": bool(unresolved),
        "too_few": False,
        "observations": per_t * len(kept) if balanced else sum(check.sizes.values()),
        "control_observations": (
            per_c * len(kept) if balanced else sum(len(x) for x in every.values())
        ),
        # The shuffles behind p (the labellings, when balanced).
        "permutations": BALANCED_PERMUTATIONS if balanced else n_permutations,
        "few": check.few,
    }


class _Balance(NamedTuple):
    """One condition's balance check (``cell_table``): observations per repeat on each side,
    their spread, the control repeats it was not imaged in, how far apart the control means
    are, the sparse repeats, those the balanced test keeps, the control the test as provided
    reads and the sizes of the sparse repeats of each side, to warn of."""

    sizes: dict[Any, int]
    control_sizes: dict[Any, int]
    spread: float
    others: int
    shift: float
    unbalanced: bool
    small: list[Any]
    kept: list[Any]
    every: dict[Any, np.ndarray]
    few: tuple[dict[Any, int], dict[Any, int]]


def _balance(
    by_t: dict[Any, np.ndarray], by_c: dict[Any, np.ndarray], every: dict[Any, np.ndarray]
) -> _Balance:
    """The balance check of one condition (see the module): the one rule of every reader. The
    balanced test needs two repeats, none of them sparse; without it the condition is compared
    with the control of its own repeats, never with another repeat's."""
    sizes = {r: len(x) for r, x in by_t.items()}
    control_sizes = {r: len(x) for r, x in by_c.items()}
    spread = max(max(n.values()) / max(min(n.values()), 1) for n in (sizes, control_sizes))
    others = len(every) - len(control_sizes)
    # How far apart the repeats' control means are: pooled, they mix those levels.
    control_means = [stable_mean(x) for x in every.values() if len(x)]
    shift = (
        max(control_means) / min(control_means)
        if control_means and min(control_means) > 0
        else np.nan
    )
    small = sorted(set(sparse(sizes)) | set(sparse(control_sizes)), key=str)
    kept = list(by_t) if (spread > IMBALANCE or others) and not small and len(by_t) > 1 else []
    if not kept:
        every, others = by_c, 0
    unbalanced = bool(spread > IMBALANCE or others)
    few = few_repeats(sizes, control_sizes)
    return _Balance(
        sizes, control_sizes, spread, others, shift, unbalanced, small, kept, every, few
    )


def _described(condition: Any, side: dict[str, Any], check: Any, s: float) -> dict[str, Any]:
    """A condition's columns that need no test: its counts, its balance (``check``), the
    variation between repeats ``s`` and whether it holds too few values."""
    by_t, by_c = side["treated_by_repeat"], side["control_by_repeat"]
    few = too_few_values(by_t, by_c, side.get("held"))
    return {
        "condition": condition,
        "control_condition": side["control_condition"],
        "observations": sum(check.sizes.values()),
        "control_observations": sum(len(x) for x in check.every.values()),
        # Not run: the repeats a test across repeats can pair, which says what decides.
        "repeats": len(repeats_compared(by_t, by_c) if few else check.sizes),
        "spread": float(check.spread),
        "other_control_repeats": check.others,
        # The test as provided pools the control of repeats the condition was not imaged in: its p
        # is kept for inspection and never reported (owner, 2026-10-05).
        "withheld": check.others > 0,
        "control_shift": check.shift,
        "unbalanced": check.unbalanced,
        "sparse_repeats": check.small,
        "between_sd": s,
        "too_few_values": few,
        "unresolved": [],
    }


def _cell_row(
    condition: Any,
    side: dict[str, Any],
    between: pd.Series,
    n_permutations: int,
    rng_for: Any,
    signed: bool = False,
) -> dict[str, Any]:
    """One condition's row of ``cell_table``."""
    by_t, by_c = side["treated_by_repeat"], side["control_by_repeat"]
    check = _balance(by_t, by_c, side["control_all"])
    every = check.every
    s = float(between.get(condition, np.nan)) if condition in between.index else np.nan
    row = _described(condition, side, check, s)
    if row["too_few_values"]:
        return row  # not run: no d, p or chance (NaN)
    d, p, d_bal, p_bal, per_t, per_c, raw_unresolved = _tests(
        by_t, by_c, every, check.kept, False, n_permutations, rng_for(condition, "raw")
    )
    scaled = normalised(by_t, every), normalised(by_c, every), normalised(every, every)
    d_n = p_n = d_bal_n = p_bal_n = np.nan
    scaled_unresolved = False
    if not signed and all(x is not None for x in scaled):
        d_n, p_n, d_bal_n, p_bal_n, _, _, scaled_unresolved = _tests(
            by_t, by_c, every, check.kept, True, n_permutations, rng_for(condition, "normalised")
        )
    return {
        **row,
        "d_cells": d,
        "p_cells": p,
        "d_cells_normalised": d_n,
        "p_cells_normalised": p_n,
        "balanced_repeats": len(check.kept),
        "balanced_cells": per_t,
        "balanced_control_cells": per_c,
        "d_balanced": d_bal,
        "p_balanced": p_bal,
        "d_balanced_normalised": d_bal_n,
        "p_balanced_normalised": p_bal_n,
        **_chance_columns(check.sizes, check.control_sizes, s, p_bal, per_t, per_c),
        # The p columns whose test is numerically unresolved (cell_test): d kept, no p.
        "unresolved": [
            column
            for column, flag in (
                ("p_cells", raw_unresolved),
                ("p_cells_normalised", scaled_unresolved),
            )
            if flag
        ],
    }


def cell_table(
    pooled: dict[Any, dict[str, Any]],
    plan: pd.DataFrame,
    n_permutations: int,
    rng_for: Any,
    signed: bool = False,
) -> pd.DataFrame:
    """One row per condition: the cell-level test pooled as provided, the balance check and,
    when unbalanced and no repeat is sparse, the balanced test, each on raw and
    normalised
    values; and the chance of p <= 0.05 without an effect. ``pooled`` maps a condition to
    its observations and the control's per repeat it was imaged in (``treated_by_repeat``,
    ``control_by_repeat``: repeat -> values), every control observation of the dataset by
    repeat (``control_all``) and the control label; ``plan`` gives the variation between
    repeats. ``rng_for(condition, values)`` gives the generator of each set of values
    (``"raw"`` or ``"normalised"``); a feature with negative values (``signed``,
    ``_repeat_statistics.has_negative``) has the raw ones only. A condition below the limits
    (``too_few_values``) has no test, no d and no chance."""
    between = plan.set_index("condition")["between_sd"] if len(plan) else pd.Series(dtype=float)
    rows = [
        _cell_row(condition, side, between, n_permutations, rng_for, signed)
        for condition, side in pooled.items()
    ]
    table = pd.DataFrame(rows, columns=CELL_COLUMNS)
    family = experiments(
        {condition: list(side["treated_by_repeat"]) for condition, side in pooled.items()}
    )
    table["experiment"] = table["condition"].map(family)
    for name, used, columns in (
        ("permutations", n_permutations, ["p_cells", "p_cells_normalised"]),
        ("balanced_permutations", BALANCED_PERMUTATIONS, ["p_balanced", "p_balanced_normalised"]),
    ):
        given = table[columns].notna().any(axis=1)
        if name == "permutations":
            given &= ~table["withheld"].astype(bool)
        table[name] = np.where(given, float(used), np.nan)
    return table


__all__ = [
    "ALPHA",
    "BALANCED_DRAWS",
    "BALANCED_PERMUTATIONS",
    "CELL_COLUMNS",
    "IMBALANCE",
    "MIN_BALANCED",
    "SPARSE",
    "TYPICAL_BETWEEN",
    "UNRESOLVED",
    "CellTest",
    "balanced_draws",
    "cell_randomization",
    "cell_table",
    "cell_test",
    "chance_without_effect",
    "effective_per_well",
    "few_repeats",
    "normalisation_refusal",
    "normalised",
    "skip_doubles",
    "sparse",
    "trusted_test",
]
