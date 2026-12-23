"""Each condition against the control across biological repeats, the repeat as the replicate.

``condition_contrast`` compares a condition with the control within each
biological repeat, and gives a test there only when each side holds at least
two technical repeats. Most experiments have one well or dish per condition
and repeat: within a repeat there is then no test, but the design still
answers the question it was built for, with the biological repeat as the
replicate (as SuperPlots do, Lord et al. 2020). ``across_repeats`` gives, per
condition and control, from the per-repeat contrasts:

- **the direction in each repeat**: how many repeats have the condition's
  mean below the control's of the same repeat, and how many above;
- **the per-repeat Cohen's d** on the observations: their mean and range;
- **the fold change** the normalised test compares: the geometric mean of the repeats'
  ratios of the condition's mean to the control's (``fold_change``; NaN when the feature
  has a value that is not positive, the raw change being ``mean_difference``);
- **a paired t-test** on the per-repeat differences of means (treated minus
  control, paired by repeat), the usual SuperPlots test; it assumes the
  differences are normally distributed;
- **the same paired t-test on the normalised values**: the log of each
  repeat's ratio of the condition's mean to the control's (each value divided
  by the mean of its repeat's control, as "normalised to the control"), which
  tests a fold change and removes a scale both wells of a repeat share; NaN
  when a value of the feature is not positive (the scale is chosen once per
  feature from all its observations, owner 2026-10-06);
- **each repeat's contrast and the t-based 95% interval** of the effect on the verdict's
  scale (fold changes, else differences; ``repeat_contrasts``, ``ci_low``, ``ci_high``),
  which the reading shows with exactly 3 repeats (plan v2, owner, 2026-10-06);
- **an exact sign-flip test** on the same differences, which assumes only that
  their sign is exchangeable without an effect: every one of the ``2 ** n``
  sign assignments is enumerated, so p is exact and never below ``2 / 2 ** n``.
  It is run only when that floor, corrected over the tests of its
  sub-experiment, can reach 0.05 (from 6 repeats for one condition); below, it
  could not help and is left out (``p_sign_flip`` NaN, its floor kept).

The p-values are corrected (Benjamini-Hochberg, the ``q_`` columns) within each
sub-experiment (``_experiments``: the conditions linked by a biological repeat
they were both compared in, numbered in ``experiment``), not over every
condition of the report: a screen's separate sub-experiments do not dilute
each other. A
condition needs at least ``MIN_REPEATS`` repeats holding both sides for either
test. A repeat's value is the mean of all its observations of the condition
(the SuperPlots replicate mean), since within a repeat the fields are not the
replicate. Like the per-repeat contrast, this compares means.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from .._seeds import group_rng
from ..metadata import REPEAT_COLUMN as REPEAT
from ..statistics import (
    contrasts_text,
    monte_carlo_p,
    paired_t,
    repeat_effect,
    repeat_values,
    scaled_by_power_of_two,
)
from ._experiments import corrected, declared, experiments, screen_wide
from ._reach import reachable

# The fewest biological repeats holding both sides for a test across repeats.
MIN_REPEATS = 3
# Why a paired test has no p (issue 90): one vocabulary for the tests, the plan and the words.
# A missing p carries one of these reasons, never inferred from the number being missing.
FEW_REPEATS = f"fewer than {MIN_REPEATS} biological repeats hold both the condition and the control"
NO_SPREAD = "the repeat effects are identical, so the paired test has no variance to test with"


def untested_reason(repeats: int, p: float) -> str | None:
    """Why a paired test of ``repeats`` repeats gave ``p``: ``FEW_REPEATS`` below the minimum,
    ``NO_SPREAD`` when enough repeats gave no p (the effects do not vary or a value is
    missing), ``None`` when there is a p."""
    if repeats < MIN_REPEATS:
        return FEW_REPEATS
    return None if np.isfinite(p) else NO_SPREAD


# The fewest repeats for the trend line "the same direction in every repeat, not significant"
# (owner, 2026-10-06, audit 8): without an effect every repeat goes the same way in 25% of
# experiments with 3 repeats, 13% with 4, 6% with 5 and 3% with 6.
TREND_REPEATS = 6
# Sign assignments enumerated at most (2 ** 16): beyond, the repeats are many and the
# assignments are drawn at random.
_EXACT_REPEATS = 16
REPEAT_COLUMNS = [
    "condition",
    "control_condition",
    "repeats",
    "lower",
    "higher",
    "mean_difference",
    "fold_change",
    "d_mean",
    "d_min",
    "d_max",
    "p_sign_flip",
    "q_sign_flip",
    "p_sign_flip_floor",
    "p_sign_flip_exact",
    "p_paired_t",
    "q_paired_t",
    "p_paired_t_normalised",
    "q_paired_t_normalised",
    "experiment",
    "status",
    "repeat_contrasts",
    "ci_low",
    "ci_high",
    "q_screen",
]


def sign_flip_floor(flips: int) -> float:
    """The smallest p an exact sign-flip test can give with ``flips`` values that are not 0,
    ``2 / 2^m`` (at most 1): a labelling and its negation give the same absolute mean, and a
    0 flips to itself. The one floor of the sign-flip tests (``whole_table.sign_floor``)."""
    return min(1.0, 2.0 / 2 ** int(flips))


def sign_flip_test(
    differences: np.ndarray, rng: np.random.Generator, n_draws: int = 20000
) -> tuple[float, float, bool]:
    """``(p, floor, exact)``: the two-sided sign-flip test of paired differences.

    Only the ``m`` differences that are not 0 are flipped, since a 0 flips to itself: every
    sign assignment is enumerated up to ``2 ** 16`` of them (p exact, never below
    ``floor = 2 / 2 ** m``), however many repeats show no difference; beyond, ``n_draws``
    random assignments, p as ``(extreme + 1) / (n_draws + 1)``.

    The differences are first multiplied by one power of two
    (``statistics.scaled_by_power_of_two``): every |mean| and the relative tie tolerance
    scale with them, so p is unchanged, and no mean overflows (four differences of 1e308
    give the exact p 0.125, not 0.75; ChatGPT review bv, B4). A value too small to survive
    that scale moves a mean by far less than the tie tolerance. Differences must be finite
    (``ValueError``; ``tested_differences`` forms them without overflow). An empty list has
    nothing to test: ``(nan, nan, True)``, no p of 0.0 (which would read as highly
    significant); callers need no check for an empty list first.
    """
    differences = np.asarray(differences, dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("the sign-flip test needs finite differences")
    n = len(differences)
    if n == 0:
        # Nothing to flip: no p (0.0 would read as highly significant), and no floor.
        return float("nan"), float("nan"), True
    (differences,) = scaled_by_power_of_two(differences)
    observed = abs(differences.mean())
    # Ties in floating point, relative to the differences' own scale (an absolute floor
    # made every flip a tie for differences near 1e-12, areas in square metres).
    tolerance = 1e-12 * float(np.abs(differences).max(initial=0.0))
    moved = differences if n <= _EXACT_REPEATS else differences[differences != 0]
    if len(moved) <= _EXACT_REPEATS:
        signs = np.array(list(product((1.0, -1.0), repeat=len(moved))))
        flipped = np.abs((signs * moved).sum(axis=1) / n)
        p = float(np.mean(flipped >= observed - tolerance))
        return p, sign_flip_floor(int(np.count_nonzero(moved))), True
    signs = rng.choice((1.0, -1.0), size=(n_draws, n))
    extreme = int((np.abs((signs * differences).mean(axis=1)) >= observed - tolerance).sum())
    return monte_carlo_p(extreme, n_draws), monte_carlo_p(0, n_draws), False


def tested_differences(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``first - second`` for the scale-invariant tests across repeats (the sign-flip test,
    the paired t): as computed when every difference is finite, else of both multiplied by
    one common power of two, so finite means never give an infinite difference (1e308 less
    -1e308; ChatGPT review bv, B4)."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    # fallback: an overflowing difference is formed again on the scaled means just below
    with np.errstate(over="ignore", invalid="ignore"):
        differences = first - second
    if np.isfinite(differences).all() or not (
        np.isfinite(first).all() and np.isfinite(second).all()
    ):
        return differences
    first, second = scaled_by_power_of_two(first, second)
    return first - second


def _log_ratios(block: pd.DataFrame, log: bool | None = None) -> np.ndarray:
    """Per repeat, log(condition mean / control mean); NaN (no test) unless the feature is
    read on the log scale (``log``, ``statistics.log_scale``; ``None``: every mean
    positive), since a ratio to a value at or below 0 has no meaning as a fold change."""
    values, ratios, _ = repeat_values(block["mean"], block["control_mean"], log)
    return ratios if values == "normalised" else np.full(len(block), np.nan)


def across_repeats(
    table: pd.DataFrame,
    repeat_col: str | None,
    random_state: int,
    log: bool | None = None,
    families: Mapping[Any, Any] | None = None,
) -> pd.DataFrame:
    """One row per condition and control across the repeats of the per-repeat ``table``
    (``condition_contrast``'s, with ``mean`` and ``control_mean``); see the module. ``log``:
    the feature's scale, from all its observations (``statistics.log_scale``), the same for
    every condition (owner, 2026-10-06); ``None`` reads it from each condition's means.
    ``families``: each condition's declared experiment (``_experiments.declared``); the
    screen-wide q when families share a control label (``q_screen``, audit 10).

    Empty when the repeats are not kept apart or no condition is compared in two repeats; a
    table without ``mean`` or ``control_mean`` raises ``ValueError``.
    """
    if repeat_col is None:
        return pd.DataFrame(columns=REPEAT_COLUMNS)
    missing = [c for c in ("mean", "control_mean") if c not in table]
    if missing:
        raise ValueError(
            f"the contrast table has no {', '.join(missing)}: the test across repeats compares "
            "the repeat means; pass condition_contrast's table"
        )
    if table.empty:
        return pd.DataFrame(columns=REPEAT_COLUMNS)
    paired = table[table["mean"].notna() & table["control_mean"].notna()]
    rows = [
        _condition_row(condition, control, block, repeat_col, random_state, log)
        for (condition, control), block in paired.groupby(
            ["condition", "control_condition"], sort=False
        )
    ]
    result = pd.DataFrame(rows, columns=REPEAT_COLUMNS)
    if result.empty or result["repeats"].max() < 2:
        return pd.DataFrame(columns=REPEAT_COLUMNS)
    return _corrected(result, paired, repeat_col, families)


def _condition_row(
    condition: Any,
    control: Any,
    block: pd.DataFrame,
    repeat_col: str,
    random_state: int,
    log: bool | None,
) -> dict[str, Any]:
    """One condition and control across the repeats of ``block``: the description, then the
    tests when at least ``MIN_REPEATS`` repeats hold both sides."""
    differences = (block["mean"] - block["control_mean"]).to_numpy(float)
    row = _described(condition, control, block, differences, repeat_col, log)
    if len(differences) < MIN_REPEATS:
        row["status"] = FEW_REPEATS
        return row
    rng = group_rng(random_state, {"condition": condition, "control": control})
    tested = tested_differences(
        block["mean"].to_numpy(float), block["control_mean"].to_numpy(float)
    )
    p, floor, exact = sign_flip_test(tested, rng)
    row.update(
        p_sign_flip=p,
        p_sign_flip_floor=floor,
        p_sign_flip_exact=exact,
        p_paired_t=paired_t(tested),
        p_paired_t_normalised=paired_t(_log_ratios(block, log)),
    )
    shown = row["p_paired_t_normalised"]
    shown = shown if np.isfinite(shown) else row["p_paired_t"]
    row["status"] = untested_reason(len(differences), shown) or "ok"
    return row


def _described(
    condition: Any,
    control: Any,
    block: pd.DataFrame,
    differences: np.ndarray,
    repeat_col: str,
    log: bool | None,
) -> dict[str, Any]:
    """A row of ``across_repeats`` before its tests: the direction per repeat, the mean
    difference and fold change, the per-repeat d, and each repeat's contrast with the t
    interval; the p-values missing."""
    # The verdict's scale: each repeat's contrast and the t interval (plan v2).
    values, compared, _ = repeat_values(block["mean"], block["control_mean"], log)
    effect = repeat_effect(values, compared)
    named = next((c for c in (REPEAT, repeat_col) if c in block), None)
    repeats = list(block[named]) if named else list(range(1, len(block) + 1))
    d = block["d_objects"].to_numpy(float)
    d = d[np.isfinite(d)]
    return {
        "condition": condition,
        "control_condition": control,
        "repeats": len(differences),
        "lower": int((differences < 0).sum()),
        "higher": int((differences > 0).sum()),
        "mean_difference": float(differences.mean()),
        "fold_change": float(np.exp(np.mean(_log_ratios(block, log)))),
        "d_mean": float(d.mean()) if len(d) else np.nan,
        "d_min": float(d.min()) if len(d) else np.nan,
        "d_max": float(d.max()) if len(d) else np.nan,
        "p_sign_flip": np.nan,
        "q_sign_flip": np.nan,
        "p_sign_flip_floor": np.nan,
        "p_sign_flip_exact": False,
        "p_paired_t": np.nan,
        "q_paired_t": np.nan,
        "p_paired_t_normalised": np.nan,
        "q_paired_t_normalised": np.nan,
        "experiment": 0,
        "status": "ok",
        "repeat_contrasts": contrasts_text(repeats, effect["contrasts"]),
        "ci_low": effect["ci_low"],
        "ci_high": effect["ci_high"],
    }


def _corrected(
    result: pd.DataFrame,
    paired: pd.DataFrame,
    repeat_col: str,
    families: Mapping[Any, Any] | None,
) -> pd.DataFrame:
    """``result`` with each condition's sub-experiment, the sign-flip tests that cannot reach
    0.05 in it left out, and the q-values within it and screen-wide."""
    # The repeats each condition is compared in; a table without them is one experiment.
    named = next((c for c in (REPEAT, repeat_col) if c in paired), None)
    held = {
        condition: list(block[named]) if named else [0]
        for condition, block in paired.groupby("condition", sort=False)
    }
    family = declared(experiments(held), families)
    result["experiment"] = result["condition"].map(family)
    floors = result["p_sign_flip_floor"].where(result["p_sign_flip"].notna())
    helpful = pd.Series(False, index=result.index)
    for members in result.groupby("experiment").groups.values():
        helpful.loc[members] = reachable(floors.loc[members])
    result.loc[result["p_sign_flip"].notna() & ~helpful, "p_sign_flip"] = np.nan
    for column in ("p_sign_flip", "p_paired_t", "p_paired_t_normalised"):
        result[column.replace("p_", "q_", 1)] = corrected(result[column], result["experiment"])
    verdict = result["p_paired_t_normalised"].fillna(result["p_paired_t"])
    result["q_screen"] = screen_wide(verdict, result["control_condition"], result["experiment"])
    return result


TARGET_COLUMNS = ["target", "reagents", "repeats", "agree", "direction"]


def reagent_agreement(table: pd.DataFrame, targets: dict[Any, Any]) -> pd.DataFrame:
    """Per target with two or more reagents (conditions), whether they agree: in how many of
    the repeats holding them all every reagent is on the same side of the control.

    ``targets`` maps a condition to its target (the FOV table's ``target`` column). Two
    independent reagents going the same way is evidence against an off-target effect of one;
    it is described, not tested (the reagents share the control, so they are not independent
    tests of the target).
    """
    if not targets or table.empty or "mean" not in table:
        return pd.DataFrame(columns=TARGET_COLUMNS)
    paired = table[table["mean"].notna() & table["control_mean"].notna()]
    paired = paired.assign(target=paired["condition"].map(targets))
    rows = []
    for target, block in paired.dropna(subset=["target"]).groupby("target", sort=False):
        reagents = list(dict.fromkeys(block["condition"]))
        if len(reagents) < 2:
            continue
        signs = np.sign(block["mean"] - block["control_mean"]).groupby(block[REPEAT]).agg(list)
        complete = signs[signs.map(len) == len(reagents)]
        same = complete.map(lambda s: len(set(s)) == 1 and s[0] != 0)
        directions = {s[0] for s in complete[same]}
        direction = (
            ("lower" if directions == {-1.0} else "higher") if len(directions) == 1 else "mixed"
        )
        rows.append(
            {
                "target": target,
                "reagents": reagents,
                "repeats": len(complete),
                "agree": int(same.sum()),
                "direction": direction if int(same.sum()) else "none",
            }
        )
    return pd.DataFrame(rows, columns=TARGET_COLUMNS)


__all__ = [
    "FEW_REPEATS",
    "MIN_REPEATS",
    "NO_SPREAD",
    "REPEAT_COLUMNS",
    "TARGET_COLUMNS",
    "TREND_REPEATS",
    "across_repeats",
    "reagent_agreement",
    "sign_flip_floor",
    "sign_flip_test",
    "tested_differences",
    "untested_reason",
]
