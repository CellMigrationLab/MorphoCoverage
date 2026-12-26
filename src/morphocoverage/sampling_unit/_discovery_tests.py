"""The discovery's tests (private): each feature and condition, in worker processes.

``feature_discovery`` hands the features out a few at a time (``tested_rows``): each one's
values per condition and repeat are pooled here (``_pooled``), and every condition's
cell-level test, paired test and per-repeat d computed (``_row``). Each test is seeded from
its feature and condition, so its row is the same in any worker and for any ``n_jobs``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .._identity import identity_key
from .._parallel import UNITS_PER_WORKER, map_units, worker_pool
from .._progress import steps
from .._seeds import group_rng
from .._statistics_roles import EVIDENCE_NOTE_COLUMN, OPPOSITE_NOTE
from .._style import low_to_high
from .._too_few import TOO_FEW
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import change, contrasts_words, listing, p_value
from ..statistics import (
    cohen_d,
    contrasts_text,
    log_scale,
    paired_t,
    repeat_effect,
    repeat_values,
)
from ._null_counts import UNRESOLVED
from ._units import control_label, side_units, sides, values_per_repeat
from .contrast_cells import trusted_test
from .contrast_repeats import MIN_REPEATS

# Why a condition was not tested, beyond one value everywhere: as provided its control would
# pool other repeats and no balanced test could be formed (contrast_cells.trusted_test), or
# there is no Cohen's d (each side holds one value of its own), or the test is numerically
# unresolved (_null_counts.UNRESOLVED: a d, no p); UNTESTED for mixed reasons.
POOLED_CONTROL = "its control would include repeats the condition was not imaged in"
# TOO_FEW (contrast_cells): below the fewest values the test runs with, not the same as no
# spread (ChatGPT review bs; owner, 2026-12-22, #788).
NO_SPREAD = "no spread within the condition and the control"
# A verdict on exactly MIN_REPEATS repeats whose log ratios vary across the repeats less than
# this share of the median over its family's tests rests on near-identical repeats (audit 10,
# owner, 2026-10-06: a fifth; a glioma verdict had 0.0018 against a median of 0.18).
NEAR_IDENTICAL = 0.2


def _pooled(
    all_groups: list,
    described: list,
    contrasts: list,
    feature: str,
    technical_col: str | None,
    scale: str | None = None,
) -> dict[Any, dict[str, Any]]:
    """Per condition (or comparison), its observations and its own control's per repeat,
    every observation of that control (a comparison's reference) per repeat, as
    ``condition_contrast`` pools them, and the feature's scale (``log``: ``scale`` when
    declared, else from all its observations, ``statistics.log_scale``)."""
    pooled: dict[Any, dict[str, Any]] = {}
    values = np.concatenate([data.feature_values(feature) for _, data in all_groups])
    log = log_scale(values, scale, repr(feature))
    every: dict[Any, dict[Any, np.ndarray]] = {}
    pairs = getattr(described, "comparisons", None) or {}
    for repeat, condition in contrasts:
        treated, controls = sides(described, repeat, condition)
        if not controls:
            continue
        t_units, _ = side_units(all_groups, feature, treated, technical_col)
        c_units, _ = side_units(all_groups, feature, controls, technical_col)
        t_values = np.concatenate([f for u in t_units for f in u])
        c_values = np.concatenate([f for u in c_units for f in u])
        if not len(t_values) or not len(c_values):
            continue
        reference = pairs[condition][1] if pairs else None
        every.setdefault(reference, {}).setdefault(repeat, c_values)
        side = pooled.setdefault(
            condition,
            {
                "condition": condition,
                "by_t": {},
                "by_c": {},
                "control_condition": control_label(described, controls),
                "reference": reference,
                "log": log,
            },
        )
        side["by_t"][repeat] = t_values
        side["by_c"][repeat] = c_values
        if repeat is None:  # the whole table: the values of each repeat, for the limits
            side["held"] = tuple(
                values_per_repeat(all_groups, feature, chosen) for chosen in (treated, controls)
            )
    for side in pooled.values():
        side["every"] = every[side["reference"]]
    return pooled


def _paired(
    by_t: dict, by_c: dict, log: bool | None = None
) -> tuple[float, str, int, int, float, float]:
    """The paired t-test on the repeat means (``statistics.repeat_values``: log ratios when
    ``log``, the feature's scale), how many repeats are lower and higher than the control, the
    test on the raw differences (as ``condition_contrast`` gives it beside, so the readout's
    reading shares this family) and the change it tests (a fold change, else the mean
    difference)."""
    means = np.array([np.mean(by_t[r]) for r in by_t])
    controls = np.array([np.mean(by_c[r]) for r in by_t])
    lower, higher = int((means < controls).sum()), int((means > controls).sum())
    values, compared, change = repeat_values(means, controls, log)
    if len(means) < MIN_REPEATS:
        return np.nan, values, lower, higher, np.nan, change
    return paired_t(compared), values, lower, higher, paired_t(means - controls), change


def _effect(by_t: dict, by_c: dict, log: bool | None) -> dict[str, Any]:
    """Each repeat's contrast on the paired test's scale and the t-based 95% interval of the
    effect (``statistics.repeat_effect``; plan v2, owner, 2026-10-06)."""
    means = np.array([np.mean(by_t[r]) for r in by_t])
    controls = np.array([np.mean(by_c[r]) for r in by_t])
    values, compared, _ = repeat_values(means, controls, log)
    effect = repeat_effect(values, compared)
    # The same change of the medians: a few very bright cells move a mean, not a median.
    medians = (np.array([np.median(side[r]) for r in by_t]) for side in (by_t, by_c))
    return {
        "median_change": repeat_values(*medians, values == "normalised")[2],
        "repeat_sd": float(np.std(compared, ddof=1)) if len(compared) > 1 else np.nan,
        "repeat_contrasts": contrasts_text(list(by_t), effect["contrasts"]),
        "ci_low": effect["ci_low"],
        "ci_high": effect["ci_high"],
    }


def near_identical(tests: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per test, whether it rests on ``MIN_REPEATS`` near-identical repeats: its repeat SD of
    the log ratios below ``NEAR_IDENTICAL`` times the median over its family's tests on log
    ratios (the sub-experiment's features and conditions); and that median. Tests read on
    differences carry their feature's units, so they are not compared."""
    flags = pd.Series(False, index=tests.index)
    medians = pd.Series(np.nan, index=tests.index, dtype=float)
    logs = tests[(tests["paired_values"] == "normalised") & tests["repeat_sd"].notna()]
    for _, block in logs.groupby("experiment", sort=False):
        median = float(block["repeat_sd"].median())
        medians[block.index] = median
        mine = (block["repeats"] == MIN_REPEATS) & (block["repeat_sd"] < NEAR_IDENTICAL * median)
        flags[block.index[mine.to_numpy()]] = True
    return flags, medians


def paired_test_note(tests: pd.DataFrame, code: str | None = None) -> str | None:
    """Why no test of ``feature_discovery``'s ``tests`` has a paired p, as the report says it
    (its caution), or None when one has. The reason comes from the repeats held, never from the
    p being missing (issue 90). ``code``: why the repeats were not paired (owner decision 68);
    None under a declared unpaired design, which has its own test."""
    if declared_unpaired(code):
        return None
    if code is not None:
        return (
            f"No paired test: {not_paired(code)}, so the test across repeats, the test of "
            "reproducibility, was skipped."
        )
    if not len(tests) or tests["p_paired"].notna().any():
        return None
    if bool((tests["repeats"] < MIN_REPEATS).all()):
        return (
            f"No paired test: fewer than {MIN_REPEATS} biological repeats hold a condition "
            "and the control."
        )
    return (
        "No paired test: the repeat effects do not vary (or a value is missing), "
        "so the test has no variance to use."
    )


def resting(tests: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """The tests reproducible across repeats (paired q at most ``alpha``) that rest on
    ``MIN_REPEATS`` near-identical repeats (``near_identical``)."""
    if "near_identical" not in tests or not len(tests):
        return tests.iloc[:0]
    significant = (tests["q_paired"] <= alpha).fillna(False)
    return tests[significant & tests["near_identical"].fillna(False).astype(bool)]


def resting_words(rows: pd.DataFrame) -> list[str]:
    """The caution (⚠️) of the verdicts that rest on near-identical repeats, with their SD
    and the family's median; empty without."""
    if not len(rows):
        return []
    named = [
        f"{r.feature} for {r.condition} (SD {r.repeat_sd:.2g}, median {r.family_sd:.2g})"
        for r in rows.itertuples()
    ]
    shown = listing(named, 4)
    return [
        (
            f"Rests on {MIN_REPEATS} near-identical repeats: {shown}. The SD of the log ratios "
            "across the repeats is under a fifth of its median over the sub-experiment's "
            "features and conditions, so the small p comes from repeats that agree almost "
            f"exactly, which {MIN_REPEATS} repeats cannot show to be typical."
        )
    ]


def opposite_words(tests: pd.DataFrame, unit: str) -> list[str]:
    """The caution (⚠️) of the tests that pass at both levels in opposite directions (their
    ``evidence_note``, #738); empty without. ``unit``: the word for one observation."""
    rows = tests[tests[EVIDENCE_NOTE_COLUMN].astype(str).str.contains(OPPOSITE_NOTE, regex=False)]
    if not len(rows):
        return []
    named = listing([f"{r.feature} ({r.condition})" for r in rows.itertuples()], 4)
    return [
        (
            f"The {unit}-level screen and the test on the repeat means both pass, but in opposite "
            f"directions: {named}. The test on the repeat means counts each biological repeat "
            "once: read its direction, and look at the repeats that hold most observations."
        )
    ]


def _per_repeat(by_t: dict, by_c: dict) -> dict[str, float]:
    """Cohen's d of the observations in each repeat (``condition_contrast``'s ``d_objects``),
    its mean and range, and the fewest and most observations on a side in one repeat, for
    the page's table across repeats and each figure's legend."""
    d = np.array([cohen_d(by_t[r], by_c[r]) for r in by_t], dtype=float)
    d = d[np.isfinite(d)]
    sizes = [len(by_t[r]) for r in by_t] + [len(by_c[r]) for r in by_t]
    return {
        "d_repeat_mean": float(d.mean()) if len(d) else np.nan,
        "d_repeat_min": float(d.min()) if len(d) else np.nan,
        "d_repeat_max": float(d.max()) if len(d) else np.nan,
        "repeat_observations_min": min(sizes),
        "repeat_observations_max": max(sizes),
    }


def _untested(test: dict[str, Any], pooled_control: bool) -> str:
    """Why a test that is not unresolved has no p: a side holds too few values, its control
    would pool other repeats, or there is no spread."""
    if test["too_few"]:
        return TOO_FEW
    return POOLED_CONTROL if pooled_control else NO_SPREAD


def _row(
    feature: str,
    condition: Any,
    side: dict[str, Any],
    n_permutations: int,
    rng: np.random.Generator,
    alpha: float,
) -> tuple[dict[str, Any], Any]:
    """One test's row, and what ``contrast_cells.refined`` reruns when its p is at most
    ``alpha`` (empty otherwise, so only those samples are kept)."""
    by_t, by_c = side["by_t"], side["by_c"]
    p_paired, paired_values, lower, higher, p_raw, change = _paired(by_t, by_c, side["log"])
    row: dict[str, Any] = {
        "feature": feature,
        "condition": condition,
        "control_condition": side["control_condition"],
        "repeats": len(by_t),
        "lower": lower,
        "higher": higher,
        "p_paired": p_paired,
        "paired_values": paired_values,
        "change": change,
        "p_paired_raw": p_raw,
        "status": "ok",
        **_per_repeat(by_t, by_c),
        **_effect(by_t, by_c, side["log"]),
    }
    values = np.concatenate([*by_t.values(), *side["every"].values()])
    if np.ptp(values) == 0:
        return {**row, "d": np.nan, "p_cells": np.nan, "status": "one value everywhere"}, []
    test = trusted_test(by_t, by_c, side["every"], n_permutations, rng, side.get("held"))
    if test["too_few"]:  # no exploratory d, in one repeat either
        row.update(dict.fromkeys(("d_repeat_mean", "d_repeat_min", "d_repeat_max"), np.nan))
    retest = test["retest"] if test["p"] <= alpha else []
    if test["unresolved"]:
        # d defined, p NaN: the arithmetic, not the data, leaves the test without a p.
        row["status"] = UNRESOLVED
    elif not np.isfinite(test["p"]):
        row["status"] = _untested(test, len(side["every"]) > len(by_c))
    return {
        **row,
        "observations": test["observations"],
        "control_observations": test["control_observations"],
        "d": test["d"],
        "p_cells": test["p"],
        "normalised": test["normalised"],
        "balanced": test["balanced"],
        "permutations": test["permutations"] if np.isfinite(test["p"]) else np.nan,
    }, retest


def _feature_tests(
    feature: str,
    pooled: dict[Any, dict[str, Any]],
    n_permutations: int,
    random_state: int,
    alpha: float,
) -> list[tuple[dict[str, Any], Any]]:
    """One feature's ``_row`` per condition, each seeded from its feature and condition, so
    the same in any worker."""
    return [
        _row(
            feature,
            side["condition"],
            side,
            n_permutations,
            group_rng(random_state, {"feature": feature, "condition": side["condition"]}),
            alpha,
        )
        for side in pooled.values()
    ]


def tested_rows(
    data: tuple[list, Any, list, str | None, dict[str, str]],
    features: list[str],
    settings: tuple[int, int, float],
    workers: int,
) -> tuple[list[dict[str, Any]], dict[int, Any], dict[Any, set]]:
    """Every feature's rows, in ``workers`` processes: ``data`` is the groups, their
    description, the contrasts, the technical-repeat column and the declared scales;
    ``settings`` the shuffles, the random state and alpha. Also what ``refined`` may rerun,
    by row, and the repeats each condition is compared in."""
    rows: list[dict[str, Any]] = []
    retests: dict[int, Any] = {}
    held: dict[Any, set] = {}
    done = steps("measurement", len(features))
    with worker_pool(workers) as pool:
        # A few features a worker at a time, so the values of every feature are never held.
        for first in range(0, len(features), workers * UNITS_PER_WORKER):
            jobs = [
                (feature, _pooled(*data[:3], feature, data[3], data[4].get(feature)))
                for feature in features[first : first + workers * UNITS_PER_WORKER]
            ]
            tested = map_units(_feature_tests, [(*job, *settings) for job in jobs], workers, pool)
            for (_, pooled), feature_rows in zip(jobs, tested, strict=True):
                for side in pooled.values():
                    held.setdefault(side["condition"], set()).update(side["by_t"])
                for row, retest in feature_rows:
                    if retest:
                        retests[len(rows)] = retest
                    rows.append(row)
            done(min(first + len(jobs), len(features)))
    return rows, retests, held


def uncompared_repeats(contrasts: list, held: dict, repeat_col: str | None) -> list[dict[str, Any]]:
    """Per condition, the biological repeats it was imaged in that no test used (the repeat
    holds no control, as ``condition_contrast`` and ``feature_ranking`` say per row) and the
    ones it was compared in; empty without a repeat column."""
    if repeat_col is None:
        return []
    imaged: dict[Any, set] = {}
    for repeat, condition in contrasts:
        imaged.setdefault(condition, set()).add(repeat)
    found = []
    for condition, repeats in imaged.items():
        compared = held.get(condition, set())
        if repeats - compared:
            found.append(
                {
                    "condition": condition,
                    "compared": sorted(compared, key=identity_key),
                    "not_compared": sorted(repeats - compared, key=identity_key),
                }
            )
    return sorted(found, key=lambda item: identity_key(item["condition"]))


def control_only_repeats(described: list, repeat_col: str | None) -> list:
    """The repeats holding only the control: in no comparison (as ``condition_contrast``)."""
    if repeat_col is None:
        return []
    compared = {d["repeat"] for d in described if not d["is_control"]}
    return sorted({d["repeat"] for d in described if d["is_control"]} - compared, key=str)


def declared_scales(scales: Mapping[str, str] | None) -> str:
    """``; declared in the Setup: velocity, the difference``: the scales the Setup declares
    (plan v2, owner, 2026-10-06), which replace the rule; empty without."""
    named = [f"{feature}, the {scale}" for feature, scale in (scales or {}).items()]
    return f"; declared in the Setup: {'; '.join(named[:6])}" if named else ""


def limited_cells(row: Mapping[str, Any]) -> list[str]:
    """Each repeat's change and the 95% t interval of a ranked row on exactly 3 repeats."""
    values = row["paired_values"]
    if row["repeats"] != MIN_REPEATS or not row["repeat_contrasts"]:
        return ["–", "–"]
    low, high = row["ci_low"], row["ci_high"]
    interval = low_to_high(change(low, values), change(high, values)) if np.isfinite(low) else "–"
    return [contrasts_words(row["repeat_contrasts"], values), interval]


def screen_wide(row: Any) -> str:
    """`` (screen-wide q 0.054)`` beside a verdict whose control label is shared by several
    families (audit 10, owner, 2026-10-06); empty otherwise."""
    q = getattr(row, "q_screen", np.nan)
    return f" (screen-wide q {p_value(q)})" if pd.notna(q) else ""


def q_text(value: float) -> str:
    """A q in the table, a dash where none was computed."""
    if not np.isfinite(value):
        return "–"
    return p_value(value)
