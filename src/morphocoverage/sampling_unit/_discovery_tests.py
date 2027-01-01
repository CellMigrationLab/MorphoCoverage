"""The discovery's tests (private): each feature and condition, in worker processes.

``feature_discovery`` hands the features out a few at a time (``tested_rows``): each one's
values per condition and repeat are pooled here (``_pooled``), and every condition's
cell-level test, paired test and per-repeat d computed (``_row``). The cell-level tests of one
condition share their shuffles (``_made_together``; owner, 1 January 2027: drawing them anew for
every feature took half the time of a large report). Each test is seeded from its condition, a
balanced one from its feature too, so a row is the same in any worker, for any ``n_jobs`` and
beside any feature.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from .._identity import identity_key
from .._parallel import map_units, worker_pool
from .._progress import steps
from .._repeat_statistics import has_negative
from .._seeds import group_rng
from .._statistics_roles import EVIDENCE_NOTE_COLUMN, OPPOSITE_NOTE
from .._too_few import TOO_FEW
from .._unequal_words import few_named
from .._unpaired_declared import declared_unpaired, not_paired
from .._wording import change_range, contrasts_words, listing
from ..statistics import (
    cohen_d,
    contrasts_text,
    log_scale,
    paired_t,
    repeat_effect,
    repeat_values,
    sd_upper_bound_factor,
)
from ._cell_sums import CellTest, cell_test, cell_tests
from ._null_counts import UNRESOLVED
from ._text_bank import section
from ._units import compared_units, control_label, sides, values_per_repeat
from .contrast_cells import provided_sides, trusted_test
from .contrast_repeats import MIN_REPEATS

TEXT = section("discovery").tests

# Why a condition was not tested, beyond one value everywhere: there is no Cohen's d (each side
# holds one value of its own), or the test is numerically unresolved (_null_counts.UNRESOLVED: a
# d, no p); UNTESTED for mixed reasons.
# TOO_FEW (contrast_cells): below the fewest values the test runs with, not the same as no
# spread (ChatGPT review bs; owner, 2026-12-22, #788).
NO_SPREAD = TEXT["no spread"]
# A verdict on exactly MIN_REPEATS repeats rests on near-identical repeats when they agree more
# closely than the scatter of their own fields allows: by chance this happens at most this often
# (owner, 26 December 2026; before, a fifth of the median over the family, which measurements
# that hardly vary, such as solidity, fell under too).
NEAR_IDENTICAL = 0.01
# The features that share their shuffles in one process, and the values they hold, at most (64 MB,
# of which a few copies are made).
FEATURES_TOGETHER = 32
VALUES_TOGETHER = 8_000_000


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
    chosen = [sides(described, *contrast) for contrast in contrasts]
    read = compared_units(all_groups, feature, chosen, technical_col)
    for (repeat, condition), (treated, controls), units in zip(
        contrasts, chosen, read, strict=True
    ):
        if not controls:
            continue
        (t_units, _), (c_units, _) = units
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
                "error": {},
                "control_condition": control_label(described, controls),
                "reference": reference,
                "who": pairs[condition][0] if pairs else condition,
                "log": log,
                "signed": has_negative(values),
            },
        )
        side["by_t"][repeat] = t_values
        side["by_c"][repeat] = c_values
        side["error"][repeat] = (field_error(t_units), field_error(c_units))
        if repeat is None:  # the whole table: the values of each repeat, for the limits
            side["held"] = tuple(
                values_per_repeat(all_groups, feature, side) for side in (treated, controls)
            )
    for side in pooled.values():
        side["every"] = every[side["reference"]]
    return pooled


def field_error(units: list[list[np.ndarray]]) -> float:
    """The standard error of the mean of all observations of one side in one repeat, from how
    much its whole fields differ within each well (between the wells where each holds one
    field); NaN with fewer than two fields to compare."""
    wells = [[f for f in unit if len(f)] for unit in units]
    wells = [w for w in wells if w]
    if wells and all(len(w) < 2 for w in wells):
        wells = [[f for w in wells for f in w]]
    total, variance, compared = 0, 0.0, False
    for well in wells:
        sizes = np.array([len(f) for f in well], dtype=float)
        sums = np.array([f.sum() for f in well], dtype=float)
        total += int(sizes.sum())
        k = len(well)
        if k > 1:
            compared = True
            apart = sums - sizes * sums.sum() / sizes.sum()
            variance += k / (k - 1) * float((apart**2).sum())
    return float(np.sqrt(variance) / total) if compared else np.nan


def _paired(
    by_t: dict, by_c: dict, log: bool | None = None
) -> tuple[float, str, int, int, float, float]:
    """The paired t-test on the repeat means (``statistics.repeat_values``: log ratios when
    ``log``, the feature's scale), how many repeats are lower and higher than the control, the
    test on the raw differences (as ``condition_contrast`` gives it beside, for the readout's
    reading) and the change it tests (a fold change, else the mean
    difference)."""
    means = np.array([np.mean(by_t[r]) for r in by_t])
    controls = np.array([np.mean(by_c[r]) for r in by_t])
    lower, higher = int((means < controls).sum()), int((means > controls).sum())
    values, compared, change = repeat_values(means, controls, log)
    if len(means) < MIN_REPEATS:
        return np.nan, values, lower, higher, np.nan, change
    return paired_t(compared), values, lower, higher, paired_t(means - controls), change


def _fields_sd(side: Mapping[str, Any], values: str) -> float:
    """The SD across repeats that the scatter of the fields alone gives the repeats' contrasts
    (log ratios when ``values`` is ``normalised``, else differences), with no other difference
    between repeats; NaN when a repeat's fields cannot tell it."""
    variances = []
    for repeat, (treated, control) in side["error"].items():
        means = np.mean(side["by_t"][repeat]), np.mean(side["by_c"][repeat])
        scale = means if values == "normalised" else (1.0, 1.0)
        variances.append((treated / scale[0]) ** 2 + (control / scale[1]) ** 2)
    return float(np.sqrt(np.mean(variances))) if variances else np.nan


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


def near_identical(tests: pd.DataFrame) -> pd.Series:
    """Per test, whether it rests on ``MIN_REPEATS`` near-identical repeats: they agree more
    closely (``repeat_sd``) than the scatter of their own fields allows (``fields_sd``), which
    happens by chance in at most ``NEAR_IDENTICAL`` of tests (chi-square of the variance). A
    test whose fields cannot tell is not flagged."""
    # The upper limit exceeded in ``NEAR_IDENTICAL`` of samples, one side of a two-sided interval.
    limit = sd_upper_bound_factor(MIN_REPEATS - 1, confidence=1 - 2 * NEAR_IDENTICAL)
    agree = tests["repeat_sd"] * limit < tests["fields_sd"]
    return (tests["repeats"] == MIN_REPEATS) & agree


def paired_test_note(tests: pd.DataFrame, code: str | None = None) -> str | None:
    """Why no test of ``feature_discovery``'s ``tests`` has a paired p, as the report says it
    (its caution), or None when one has. The reason comes from the repeats held, never from the
    p being missing (issue 90). ``code``: why the repeats were not paired (owner decision 68);
    None under a declared unpaired design, which has its own test."""
    if declared_unpaired(code):
        return None
    if code is not None:
        return TEXT["not paired"].format(why=not_paired(code))
    if not len(tests) or tests["p_paired"].notna().any():
        return None
    enough = tests["repeats"] >= MIN_REPEATS
    if not enough.any():
        return TEXT["few repeats"]
    flat = list(dict.fromkeys(tests.loc[enough, "condition"].astype(str)))
    few = [c for c in dict.fromkeys(tests["condition"].astype(str)) if c not in flat]
    if few:  # each condition with its own reason
        return TEXT["few and flat"].format(few=listing(few, 4), flat=listing(flat, 4))
    return TEXT["no variance"]


def resting(tests: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """The tests reproducible across repeats (paired p at most ``alpha``) that rest on
    ``MIN_REPEATS`` near-identical repeats (``near_identical``)."""
    if "near_identical" not in tests or not len(tests):
        return tests.iloc[:0]
    significant = (tests["p_paired"] <= alpha).fillna(False)
    return tests[significant & tests["near_identical"].fillna(False).astype(bool)]


def resting_words(rows: pd.DataFrame) -> list[str]:
    """The caution (⚠️) of the verdicts that rest on near-identical repeats, with their SD
    and the one the scatter of their fields alone gives; empty without."""
    if not len(rows):
        return []
    named = [
        f"{r.feature} for {r.condition} (SD {r.repeat_sd:.2g}, fields alone {r.fields_sd:.2g})"
        for r in rows.itertuples()
    ]
    shown = listing(named, 4)
    return [TEXT["near identical"].format(named=shown, times=round(1 / NEAR_IDENTICAL))]


def opposite_words(tests: pd.DataFrame, unit: str) -> list[str]:
    """The caution (⚠️) of the tests that pass at both levels in opposite directions (their
    ``evidence_note``, #738); empty without. ``unit``: the word for one observation."""
    rows = tests[tests[EVIDENCE_NOTE_COLUMN].astype(str).str.contains(OPPOSITE_NOTE, regex=False)]
    if not len(rows):
        return []
    named = listing([f"{r.feature} ({r.condition})" for r in rows.itertuples()], 4)
    return [TEXT["opposite"].format(unit=unit, named=named)]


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


def _row(
    feature: str,
    condition: Any,
    side: dict[str, Any],
    n_permutations: int,
    rng: np.random.Generator,
    made: CellTest | None = None,
) -> dict[str, Any]:
    """One test's row; ``made``: its cell-level test, when it was made with others."""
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
        "fields_sd": _fields_sd(side, paired_values),
    }
    values = np.concatenate([*by_t.values(), *side["every"].values()])
    if np.ptp(values) == 0:
        return {**row, "d": np.nan, "p_cells": np.nan, "status": "one value everywhere"}
    test = trusted_test(
        by_t, by_c, side["every"], n_permutations, rng, side.get("held"), side["signed"], made
    )
    if test["too_few"]:  # no exploratory d, in one repeat either
        row.update(dict.fromkeys(("d_repeat_mean", "d_repeat_min", "d_repeat_max"), np.nan))
    if test["unresolved"]:
        # d defined, p NaN: the arithmetic, not the data, leaves the test without a p.
        row["status"] = UNRESOLVED
    elif not np.isfinite(test["p"]):
        row["status"] = TOO_FEW if test["too_few"] else NO_SPREAD
    return {
        **row,
        "observations": test["observations"],
        "control_observations": test["control_observations"],
        "d": test["d"],
        "p_cells": test["p"],
        "normalised": test["normalised"],
        "balanced": test["balanced"],
        "permutations": test["permutations"] if np.isfinite(test["p"]) else np.nan,
        "few_repeats": few_named((side["who"], side["control_condition"]), test["few"]),
    }


def _made_together(
    jobs: list[tuple[str, dict[Any, dict[str, Any]]]], n_permutations: int, random_state: int
) -> dict[tuple[str, Any], CellTest]:
    """The cell-level tests as provided of several features, by feature and condition. Those of a
    condition that hold as many observations on each side share their shuffles, seeded from the
    condition, so a test is the same whichever features are tested beside it. One condition at a
    time: its values are let go before the next one's are made."""
    made = {}
    for key in dict.fromkeys(key for _, pooled in jobs for key in pooled):
        alike: dict[tuple[int, int], list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for feature, pooled in jobs:
            sides = _provided(pooled[key]) if key in pooled else None
            if sides is not None:
                alike.setdefault((len(sides[0]), len(sides[1])), []).append((feature, *sides))
        for columns in alike.values():
            condition = next(pooled[key]["condition"] for _, pooled in jobs if key in pooled)
            rng = group_rng(random_state, {"condition": condition})
            if len(columns) == 1:  # alone, the sums of the smaller side are fewer
                tests = [cell_test(*columns[0][1:], n_permutations, rng)]
            else:
                treated, control = (np.column_stack([c[i] for c in columns]) for i in (1, 2))
                tests = cell_tests(treated, control, n_permutations, rng)
            made |= {(c[0], key): test for c, test in zip(columns, tests, strict=True)}
    return made


def _provided(side: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """``provided_sides`` of one condition's values of one feature."""
    return provided_sides(
        side["by_t"], side["by_c"], side["every"], side.get("held"), side["signed"]
    )


def _features_tests(
    jobs: list[tuple[str, dict[Any, dict[str, Any]]]], n_permutations: int, random_state: int
) -> list[list[dict[str, Any]]]:
    """Each feature's ``_row`` per condition, the same in any worker: the test as provided is
    seeded from its condition (``_made_together``), a balanced one from its feature and
    condition."""
    made = _made_together(jobs, n_permutations, random_state)
    return [
        [
            _row(
                feature,
                side["condition"],
                side,
                n_permutations,
                group_rng(random_state, {"feature": feature, "condition": side["condition"]}),
                made.get((feature, key)),
            )
            for key, side in pooled.items()
        ]
        for feature, pooled in jobs
    ]


def tested_rows(
    data: tuple[list, Any, list, str | None, dict[str, str]],
    features: list[str],
    settings: tuple[int, int],
    workers: int,
) -> tuple[list[dict[str, Any]], dict[Any, set]]:
    """Every feature's rows, in ``workers`` processes: ``data`` is the groups, their
    description, the contrasts, the technical-repeat column and the declared scales;
    ``settings`` the shuffles and the random state. Also the repeats each condition is compared
    in."""
    rows: list[dict[str, Any]] = []
    held: dict[Any, set] = {}
    done = steps("measurement", len(features))
    together = _features_together(data, features, workers)
    with worker_pool(workers) as pool:
        for first in range(0, len(features), workers * together):
            jobs = [
                (feature, _pooled(*data[:3], feature, data[3], data[4].get(feature)))
                for feature in features[first : first + workers * together]
            ]
            shares = [jobs[i : i + together] for i in range(0, len(jobs), together)]
            tell = partial(_tell, done, first, together, first + len(jobs))
            made = [(share, *settings) for share in shares]
            shared = map_units(_features_tests, made, workers, pool, done=tell)
            tested = [rows_ for share in shared for rows_ in share]
            for (_, pooled), feature_rows in zip(jobs, tested, strict=True):
                for side in pooled.values():
                    held.setdefault(side["condition"], set()).update(side["by_t"])
                rows += feature_rows
    return rows, held


def _features_together(data: tuple, features: list[str], workers: int) -> int:
    """How many features one worker tests at a time: sharing the shuffles among more than
    ``FEATURES_TOGETHER`` gains little, and no more than hold ``VALUES_TOGETHER`` values (the
    control's again for every condition), so the values of a wide table are never all held."""
    if not features:
        return 1
    first = _pooled(*data[:3], features[0], data[3], data[4].get(features[0]))
    sides = [x for side in first.values() for x in (side["by_t"], side["every"])]
    values = sum(len(held) for side in sides for held in side.values())
    most = min(FEATURES_TOGETHER, VALUES_TOGETHER // max(values, 1), -(-len(features) // workers))
    return max(1, most)


def _tell(done: Any, first: int, together: int, last: int, shares: int) -> None:
    """Say how many features are tested once ``shares`` of them are."""
    done(min(first + shares * together, last))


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
    interval = change_range(low, high, values) if np.isfinite(low) else "–"
    return [contrasts_words(row["repeat_contrasts"], values), interval]
