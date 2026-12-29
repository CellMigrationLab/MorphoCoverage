"""Planning the next experiment at the design the user ran: what to change within a repeat.

A dataset is one experiment, pooled as provided, and its number of biological
repeats is the design the user runs. The plan says what can be changed within
that design, per condition against the control, from the per-repeat contrasts
of ``condition_contrast`` (their Cohen's d and its bootstrap interval from the
fields resampled as acquired, ``contrast_sampling``):

- **the fields a side per repeat**: the most any repeat needs to resolve the
  difference within it, projected from the part of its interval within wells
  (``contrast_sampling.projected_fields``, owner 2026-10-05: fewer than acquired
  where it is resolved, more where it is not); ``inf`` when some repeat's
  difference is too small to settle, or its wells differ too much for more fields
  to resolve it;
- **what limits it**: the sampling error within a repeat against the variation between
  repeats (the repeat values' spread beyond that sampling error, which more fields cannot
  reduce; it needs two repeats), on the values the paired t-test compares (below). When the
  repeats vary more than their sampling error, more fields per repeat help little. The
  report no longer prints it as a verdict (owner, 2026-10-02: from 3 repeats it
  contradicted the readings, and docs/advanced/optimise/optimise.md, P10, needs 5 or more units);
  the column stays for the advice of "Did I image enough?" (``_html_sections``);
- **the repeats needed**: the fewest biological repeats (from ``MIN_REPEATS``, the paired
  test's minimum, to ``MAX_REPEATS``) for which a paired t-test on the repeat values reaches
  ``power`` at p of 0.05, with the fields acquired and with twice as many (which halve
  only the part of the sampling error within wells, ``between_share``; owner, 2026-10-05).
  The values are the test's (``contrast_repeats``): the log of each repeat's ratio of the
  condition's mean to the control's when the feature is read on the log scale (every value
  positive, ``log``; ``planned_on``
  ``"log ratio"``, the change a fold change ``change``), else the difference of the means
  (``"difference"``). Their sampling error within a repeat is the bootstrap's
  (``contrast_sampling``), which shrinks as ``1 / sqrt(fields)``; where a value or its error
  is not finite the plan rests on the per-repeat Cohen's d (``"d"``). A table missing
  any of ``mean``, ``control_mean``, ``log_ratio_se``, ``difference_se``, ``d_low``,
  ``d_high``, ``widened`` or ``between_share`` is refused, never planned on d or on less in
  their place.
  The number is ``MARGIN`` times the fewest (owner, 29 December 2026): the difference and the
  variation seen in a few repeats are uncertain, and with the fewest alone a true difference was
  found in 70% of the simulated experiments, not in 80%; with the margin in 83%.
  The plan holds at ``alpha`` (``alpha_planned``), as the test does: neither is corrected for
  the number of tests (owner, 28 December 2026).

``d_mean``, ``between_sd`` and ``within_se`` stay on Cohen's d (the cell-level screen's
chance of p <= 0.05 without an effect uses ``between_sd``, ``contrast_cells``).

**One value for each condition and repeat** (a blot; owner, 28 December 2026): no repeat has an
interval of d, so from ``MIN_REPEATS`` repeats on the repeats needed rest on the values the
paired test compares and on their spread, which holds the error within a repeat too.

With one repeat the variation between repeats is unknown: the plan gives the
fields a side and says so. Every repeat compared counts in ``repeats`` and ``d_mean``; the
rest rests on the repeats with an interval of d, and with fewer than two of them the
variation between repeats is not estimated (``status``). The variation between repeats
estimated from two or three repeats is itself uncertain, so the numbers are a guide.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .._checks import is_integer, is_number
from ..metadata import REPEAT_COLUMN as REPEAT
from ..statistics import ALPHA, POWER, describe, repeat_values
from ._cell_chance import equal_sides
from ._experiments import experiments
from .contrast_repeats import MIN_REPEATS, with_both_means
from .contrast_sampling import PRACTICAL, projected_fields

MAX_REPEATS = 30
# The repeats advised, as a multiple of the fewest that reach the power (see the module).
MARGIN = 1.5
_Z = float(stats.norm.ppf(0.975))
# The columns the plan reads: the paired test's values and their sampling errors, and the
# interval of d with the part of it between wells (``contrast_sampling``).
_TEST_COLUMNS = ("mean", "control_mean", "log_ratio_se", "difference_se")
_PLAN_INPUTS = (*_TEST_COLUMNS, "d_low", "d_high", "widened", "between_share")
PLAN_COLUMNS = [
    "condition",
    "control_condition",
    "repeats",
    "d_mean",
    "between_sd",
    "within_se",
    "planned_on",
    "change",
    "fields_per_repeat",
    "power_fields_per_repeat",
    "limited_by",
    "repeats_needed",
    "repeats_needed_twice_fields",
    "planned_effect",
    "planned_sd",
    "alpha_planned",
    "experiment",
    "status",
]


MISSING_VALUE = "a value the plan needs is missing, so the repeats needed are not planned"
DEGENERATE = (
    "the estimated variance of the repeat effects is zero: the plan is not defined there, "
    "which is not evidence of no power"
)


def _check_plan(**values: Any) -> None:
    """The planning inputs, strictly: finite real delta and sd (sd not negative), alpha and
    power in (0, 1), a whole number of repeats (booleans and strings are refused)."""
    for name, value in values.items():
        if name == "repeats":
            if not is_integer(value) or value < 1:
                raise ValueError(f"repeats must be a whole number of at least 1, not {value!r}")
        elif not is_number(value) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number, not {value!r}")
        elif name in ("alpha", "power") and not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1, not {value!r}")
        elif name == "sd" and value < 0:
            raise ValueError(f"sd must not be negative, not {value!r}")


def paired_power(delta: float, sd: float, repeats: int, alpha: float) -> float:
    """The power of a two-sided paired t-test on ``repeats`` differences of mean ``delta`` and
    standard deviation ``sd``; 0 below two repeats (no test can run); NaN when ``sd`` is zero
    (a degenerate variance estimate, ``DEGENERATE``, not evidence of zero power)."""
    _check_plan(delta=delta, sd=sd, repeats=repeats, alpha=alpha)
    if repeats < 2:
        return 0.0
    if sd == 0:
        return float("nan")
    df = repeats - 1
    critical = float(stats.t.ppf(1 - alpha / 2, df))
    shift = delta * np.sqrt(repeats) / sd
    # The lower tail as the upper tail of the mirrored shift: scipy's noncentral t cdf
    # returns NaN far in its tail (scipy 1.17), while its sf stays exact there.
    upper = float(stats.nct.sf(critical, df, shift))
    lower = float(stats.nct.sf(critical, df, -shift))
    return upper + (lower if np.isfinite(lower) else 0.0)


def repeats_needed(delta: float, sd: float, alpha: float, power: float = POWER) -> float:
    """The fewest repeats (``MIN_REPEATS`` to ``MAX_REPEATS``) reaching ``power``; ``inf``
    beyond; NaN when ``sd`` is zero (``DEGENERATE``). It starts at the paired test's minimum:
    two repeats are never tested, whatever their power would be (audit 10, owner, 2026-10-06)."""
    _check_plan(delta=delta, sd=sd, alpha=alpha, power=power)
    if sd == 0:
        return float("nan")
    for repeats in range(MIN_REPEATS, MAX_REPEATS + 1):
        if paired_power(abs(delta), sd, repeats, alpha) >= power:
            return float(repeats)
    return np.inf


def _fields_per_repeat(block: pd.DataFrame, power: float = 0.5) -> float:
    """The most fields a side any repeat needs to resolve its difference: the fields at which
    its interval's half-width falls below |d|, from its part within wells
    (``projected_fields``; fewer than acquired where it is resolved); ``inf`` when a repeat's
    difference is too small to settle with ``PRACTICAL`` times its fields, or the part
    between wells alone is as wide as |d|. ``power``: the share of experiments that would show
    a difference as large as the one seen."""
    needed = []
    for row in block.to_dict("records"):
        fields = equal_sides(float(row["fields"]), float(row["control_fields"]))
        share = row["between_share"]
        ask = (fields, abs(row["d_objects"]), row["d_low"], row["d_high"], share)
        projected, between = projected_fields(*ask)
        too_many = between or projected > PRACTICAL * fields
        projected, _ = projected_fields(*ask, power)
        needed.append(np.inf if too_many else max(2.0, np.ceil(projected)))
    return max(needed) if needed else np.nan


def _d_errors(block: pd.DataFrame) -> np.ndarray:
    """The sampling error of each repeat's d, from its interval before it was ``widened`` for
    few fields (``contrast_sampling``)."""
    width = (block["d_high"] - block["d_low"]) / block["widened"]
    return (width / (2 * _Z)).to_numpy(float)


def _test_values(
    block: pd.DataFrame, log: bool | None = None
) -> tuple[str, np.ndarray, np.ndarray]:
    """The values the paired t-test compares, per repeat, and their sampling errors: the log
    ratios on the feature's log scale (``log``), else the differences
    (``statistics.repeat_values``, as the test chooses); Cohen's d when a value or its
    sampling error is not finite."""
    d_errors = _d_errors(block)
    values, compared, _ = repeat_values(block["mean"], block["control_mean"], log)
    column = "log_ratio_se" if values == "normalised" else "difference_se"
    errors = block[column].to_numpy(float)
    if not (np.isfinite(compared).all() and np.isfinite(errors).all()):
        return "d", block["d_objects"].to_numpy(float), d_errors
    return ("log ratio" if values == "normalised" else "difference"), compared, errors


def _change(table: pd.DataFrame, condition: Any, control: Any, log: bool | None) -> float:
    """The change against the control over every repeat holding both means, as the verdict
    gives it (``statistics.repeat_values``), whether or not a repeat has an interval of d."""
    rows = table[(table["condition"] == condition) & (table["control_condition"] == control)]
    rows = with_both_means(rows)
    return repeat_values(rows["mean"], rows["control_mean"], log)[2] if len(rows) else np.nan


def repeat_plan(
    table: pd.DataFrame,
    alpha: float = ALPHA,
    power: float = POWER,
    log: bool | None = None,
) -> pd.DataFrame:
    """One row per condition and control: the plan for the next experiment (see the module).

    ``table`` is ``condition_contrast``'s per-repeat table (with ``d_low``/``d_high``, and
    ``mean``, ``control_mean``, ``difference_se`` and ``log_ratio_se``); ``log`` the
    feature's scale (``statistics.log_scale``; ``None``: read from each condition's means);
    A table without ``mean``, ``control_mean``, ``log_ratio_se``, ``difference_se``,
    ``d_low``, ``d_high``, ``widened`` or ``between_share`` raises ``ValueError``.
    """
    missing = [c for c in _PLAN_INPUTS if c not in table]
    if missing:
        raise ValueError(
            f"the contrast table has no {', '.join(missing)}: the plan powers the paired test "
            "on the repeat means and their sampling errors, with the interval of d and its "
            "part between wells, and is never planned without them; pass "
            "condition_contrast's table"
        )
    if table.empty:
        return pd.DataFrame(columns=PLAN_COLUMNS)
    # Every repeat with both means is compared, as the paired test counts them, also where one
    # observation a side leaves d undefined (#305).
    both = table["mean"].notna() & table["control_mean"].notna()
    compared = table[table["d_objects"].notna() | both]
    groups = list(compared.groupby(["condition", "control_condition"], sort=False))
    named = REPEAT if REPEAT in compared else None
    held = {condition: list(block[named]) if named else [0] for (condition, _), block in groups}
    family = experiments(held)
    rows = []
    for (condition, control), whole in groups:
        # Every repeat compared counts; the plan rests on those with an interval of d.
        block = whole[whole["d_low"].notna()]
        planned = alpha
        row = _plan_row(condition, control, whole, block, planned, family[condition])
        if len(block):
            _plan(row, table, block, power, log)
        elif len(whole) >= MIN_REPEATS and _single_values(whole):
            _plan_single(row, whole, power, log)
        rows.append(row)
    return pd.DataFrame(rows, columns=PLAN_COLUMNS)


def _plan_row(
    condition: Any,
    control: Any,
    whole: pd.DataFrame,
    block: pd.DataFrame,
    alpha_planned: float,
    experiment: Any,
) -> dict[str, Any]:
    """A condition's row before its plan: the repeats compared and their mean d, the fields
    a side, and why the variation between repeats is not estimated, if it is not."""
    d = whole["d_objects"]
    row: dict[str, Any] = {
        "condition": condition,
        "control_condition": control,
        "repeats": len(d),
        "d_mean": float(d.mean()),  # over the repeats where d is defined
        "between_sd": np.nan,
        "within_se": np.nan,
        "planned_on": "d",
        "change": np.nan,
        "fields_per_repeat": _fields_per_repeat(block),
        "power_fields_per_repeat": _fields_per_repeat(block, POWER),
        "limited_by": "",
        "repeats_needed": np.nan,
        "repeats_needed_twice_fields": np.nan,
        "planned_effect": np.nan,
        "planned_sd": np.nan,
        "alpha_planned": alpha_planned,
        "experiment": experiment,
        "status": "ok",
    }
    if len(d) < 2:
        row["status"] = "one biological repeat: the variation between repeats is unknown"
    elif len(block) < 2:
        row["status"] = (
            f"{len(block)} of {len(d)} repeats with an interval of d (two fields a side): "
            "the variation between repeats is not estimated"
        )
    return row


def _plan(
    row: dict[str, Any], table: pd.DataFrame, block: pd.DataFrame, power: float, log: bool | None
) -> None:
    """The plan filled into ``row`` from the repeats with an interval of d (``block``): the
    sampling error within repeats, the values planned on, and with two or more repeats the
    variation between them and the repeats needed at the fields acquired and at twice."""
    d_within = float(np.mean(_d_errors(block) ** 2))
    planned_on, values, errors = _test_values(block, log)
    within = float(np.mean(errors**2))
    # Twice the fields halve only the part of each repeat's sampling error within wells
    # (``between_share``, owner 2026-10-05, #96); the part between wells stays.
    shares = block["between_share"].fillna(0.0).to_numpy(float)
    within_twice = float(np.mean(errors**2 * (shares + (1 - shares) / 2)))
    mean = float(values.mean())
    condition, control = row["condition"], row["control_condition"]
    row["within_se"] = float(np.sqrt(d_within))
    row["planned_on"] = planned_on
    row["change"] = _change(table, condition, control, log) if planned_on != "d" else np.nan
    if len(block) < 2:
        return
    d = block["d_objects"].to_numpy(float)
    row["between_sd"] = float(np.sqrt(max(0.0, float(np.var(d, ddof=1)) - d_within)))
    between = max(0.0, float(np.var(values, ddof=1)) - within)
    row["limited_by"] = "between repeats" if between > within else "within repeats"
    for column, error in (
        ("repeats_needed", within),
        ("repeats_needed_twice_fields", within_twice),
    ):
        _needed(row, column, mean, between + error, power)


def _single_values(whole: pd.DataFrame) -> bool:
    """Whether every repeat holds one value of the condition and one of its control."""
    held = whole.reindex(columns=["observations", "control_observations", "mean", "control_mean"])
    return bool(held.iloc[:, :2].eq(1).all(axis=None) and held.notna().all(axis=None))


def _plan_single(row: dict[str, Any], whole: pd.DataFrame, power: float, log: bool | None) -> None:
    """The plan of single values filled into ``row``, from the values of the paired test."""
    values, compared, row["change"] = repeat_values(whole["mean"], whole["control_mean"], log)
    row["planned_on"] = "log ratio" if values == "normalised" else "difference"
    row["status"] = "ok"
    seen = describe(compared, ("mean", "sd"))
    _needed(row, "repeats_needed", seen["mean"], seen["sd"] ** 2, power)


def _needed(row: dict[str, Any], column: str, mean: float, variance: float, power: float) -> None:
    """The repeats needed into ``row[column]``, for repeat effects of ``mean`` and
    ``variance``; a missing value or a degenerate variance said in ``status``."""
    sd = float(np.sqrt(variance))
    if not (np.isfinite(mean) and np.isfinite(sd)):
        row["status"] = MISSING_VALUE  # said, never read as zero power
        return
    planned = np.ceil(MARGIN * repeats_needed(mean, sd, row["alpha_planned"], power))
    row[column] = planned if not planned > MAX_REPEATS else np.inf
    if column == "repeats_needed":
        row["planned_effect"], row["planned_sd"] = mean, sd
    if np.isnan(row[column]) and row["status"] == "ok":
        row["status"] = DEGENERATE


__all__ = [
    "ALPHA",
    "DEGENERATE",
    "MARGIN",
    "MAX_REPEATS",
    "MISSING_VALUE",
    "PLAN_COLUMNS",
    "POWER",
    "paired_power",
    "repeat_plan",
    "repeats_needed",
]
