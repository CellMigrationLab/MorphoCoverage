"""Conditions compared when each comes from different biological repeats (the unpaired design).

In a tissue microarray each condition comes from different patients: a patient is a biological
repeat, its cores are its fields of view, and no patient holds both a condition and its control,
so the paired t-test has nothing to pair. When the user declares this design (MorphoBricks-Spec
ADR 0017; never inferred from the tables), each condition is compared with its own control by
**Welch's t-test on the biological-repeat means**:

- one value per biological repeat (``repeat_group``) and side, the mean of the repeat's
  observations, as the paired test reads it, on the same scale (``statistics.log_scale``: the
  logs when every observation of the feature is positive or the feature is declared a ratio);
- n is the number of biological repeats on each side, never the fields or the cells;
- the effect is a fold change (the ratio of the geometric means of the repeat means) or a mean
  difference, with its Welch 95% interval (``statistics.welch_t``); no standardised effect;
- the p-values are corrected (Benjamini-Hochberg, ``q``) over every feature and condition of a
  sub-experiment (``_experiments``), as the paired test's. A comparison is made in the repeats
  of both its sides, so the conditions that share a control are in one sub-experiment; the
  controls compared with a master control are corrected in the family of their rows.

A comparison the design cannot support has a ``code`` and no p, and the repeat means
(``UnpairedContrast.means``) stay as a description:

- ``few_repeats_per_arm``: fewer than ``MIN_REPEATS`` biological repeats on a side;
- ``no_variance``: the repeat means do not vary on either side;
- ``unpaired_repeat_in_both_arms``: a biological repeat holds both sides, so they are not
  independent; the comparison is refused, never tested without that repeat;
- ``needs_paired_design``: two conditions each normalised to its own control in the same
  repeat (``across_normalised``).

Without ``repeat_group`` the biological repeats cannot be counted, and the whole test is
refused (``PairingRefused``, ``unpaired_without_repeat_group``), never run on folder names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._acquisition import ACQUISITION, acquisition_identity
from .._condition_ids import PairingRefused
from .._control import (
    ACROSS,
    CONTRAST_COLUMNS,
    OWN,
    check_contrast_table,
    comparison_label,
    not_found,
    table_conditions,
)
from .._frozen import owned
from .._identity import identity_key
from .._repeat_groups import pair_by_repeat_group
from .._wording import count, listing
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, REPEAT_GROUP_COLUMN, column_names
from ..schema import ValidatedInput, fov_positions, validate_input_tables
from ..statistics import benjamini_hochberg, log_scale, stable_mean, welch_t
from ._experiments import declared, experiments
from .contrast_repeats import MIN_REPEATS

FEW_REPEATS_PER_ARM = "few_repeats_per_arm"
NO_VARIANCE = "no_variance"
REPEAT_IN_BOTH_ARMS = "unpaired_repeat_in_both_arms"
WITHOUT_REPEAT_GROUP = "unpaired_without_repeat_group"
NEEDS_PAIRED_DESIGN = "needs_paired_design"

TEST_COLUMNS = [
    "feature",
    "comparison",
    "kind",
    "condition",
    "control_condition",
    "n_condition",
    "n_control",
    "repeats_condition",
    "repeats_control",
    "values",
    "effect",
    "ci_low",
    "ci_high",
    "t",
    "df",
    "p",
    "q",
    "family",
    "code",
    "status",
]
MEAN_COLUMNS = ["feature", "condition", REPEAT_COLUMN, "fields", "observations", "mean"]
_UNTESTED = dict.fromkeys(("effect", "ci_low", "ci_high", "t", "df", "p"), np.nan)


@owned("tests", "means", "settings")
@dataclass(frozen=True)
class UnpairedContrast:
    """Each condition against its own control, their biological repeats different.

    - ``tests``: one row per feature and comparison (``TEST_COLUMNS``): the biological repeats
      on each side (``n_condition``, ``n_control``, and which), the scale (``values``:
      ``normalised`` for a fold change, else ``raw``), the ``effect`` and its 95% interval,
      Welch's ``t``, ``df``, ``p`` and the corrected ``q`` within its ``family``; or the
      ``code`` and, in words, the ``status`` that say why it has no p (``""`` and ``ok``).
    - ``means``: one row per feature, condition and biological repeat: its fields, its
      observations and their mean (``MEAN_COLUMNS``), what the test reads; descriptive. A
      repeat without a value has no mean and is not counted in n.
    - ``settings``: the features, the design, the declared scales and the acquisition."""

    tests: pd.DataFrame
    means: pd.DataFrame
    settings: dict[str, Any]


def _comparisons(
    control: Mapping[str, Any] | None, contrasts: pd.DataFrame | None, held: list[Any]
) -> pd.DataFrame:
    """The comparisons as a contrast table: ``contrasts``, else every condition of ``held``
    against the one ``control``; a condition the tables do not hold is refused."""
    if contrasts is None:
        named = control[CONDITION_COLUMN]
        rows = [(OWN, c, named, comparison_label(c, named)) for c in held if c != named]
        table = pd.DataFrame(rows, columns=["kind", "condition", "reference", "label"])
        table = table.reindex(columns=CONTRAST_COLUMNS).assign(family=OWN)
        absent = [(named, named)]
    else:
        table = contrasts
        absent = [(c, c) for c in table_conditions(table)]
    if problem := not_found(absent, held):
        raise ValueError(problem)
    return table


def _repeat_means(data: ValidatedInput, features: Sequence[str]) -> pd.DataFrame:
    """Each feature's mean per condition and biological repeat, over the repeat's
    observations (``UnpairedContrast.means``); a repeat without a value has no mean (NaN)."""
    fovs = data.fovs.reset_index(drop=True)
    keys = [CONDITION_COLUMN, REPEAT_COLUMN]
    fields = fovs.groupby(keys, sort=False).indices
    order = sorted(fields, key=lambda key: tuple(identity_key(part) for part in key))
    position = fov_positions(data, data.fovs)
    members = {key: np.flatnonzero(np.isin(position, fields[key])) for key in order}
    rows = []
    for feature in features:
        values = data.feature_values(feature)
        for condition, repeat in order:
            mine = values[members[condition, repeat]]
            mine = mine[~np.isnan(mine)]
            row = (condition, repeat, len(fields[condition, repeat]), len(mine), stable_mean(mine))
            rows.append((feature, *row))
    return pd.DataFrame(rows, columns=MEAN_COLUMNS)


def _refused(entry: Mapping[str, Any], shared: list[Any]) -> tuple[str, str]:
    """Why the design itself refuses a comparison (``shared``: the biological repeats holding
    both sides), as ``(code, status)``; ``("", "ok")`` when it does not."""
    if entry["kind"] == ACROSS:
        return NEEDS_PAIRED_DESIGN, (
            "not assessed: it divides each condition by the control of the same biological "
            "repeat, which an unpaired design does not have"
        )
    if shared:
        hold = "holds" if len(shared) == 1 else "hold"
        return REPEAT_IN_BOTH_ARMS, (
            f"refused: {count(len(shared), 'biological repeat')} {hold} both "
            f"{entry['condition']} and {entry['reference']} ({listing(shared, len(shared))}), "
            "so the two sides are not independent; declare the paired design if the repeats "
            f"are paired, or correct {REPEAT_GROUP_COLUMN}"
        )
    return "", "ok"


def _tested(entry: Mapping[str, Any], sides: list[pd.DataFrame], log: bool) -> dict[str, Any]:
    """One feature and comparison tested on the repeat means of its two ``sides``, or the
    code that says why not (``TEST_COLUMNS`` but the feature, ``q`` and ``family``)."""
    n, m = (len(side) for side in sides)
    code, status = entry["code"], entry["status"]
    found = dict(_UNTESTED)
    if not code and min(n, m) < MIN_REPEATS:
        code = FEW_REPEATS_PER_ARM
        status = (
            f"not assessed: {count(n, 'biological repeat')} of {entry['condition']} and {m} of "
            f"{entry['reference']}; the test needs at least {MIN_REPEATS} on each side"
        )
    elif not code:
        found = welch_t(*(side["mean"].to_numpy(float) for side in sides), log)
        if np.isnan(found["p"]):
            code = NO_VARIANCE
            status = (
                "not assessed across repeats: the means of the biological repeats do not vary "
                "on either side, so the test has no variance to test with"
            )
    return {
        "comparison": entry["label"],
        "kind": entry["kind"],
        "condition": entry["condition"],
        "control_condition": entry["reference"],
        "n_condition": n,
        "n_control": m,
        "repeats_condition": list(sides[0][REPEAT_COLUMN]),
        "repeats_control": list(sides[1][REPEAT_COLUMN]),
        "values": "normalised" if log else "raw",
        **found,
        "code": code,
        "status": status,
    }


def _designed(
    table: pd.DataFrame, fovs: pd.DataFrame, families: Mapping[Any, Any] | None
) -> list[dict[str, Any]]:
    """Each comparison with what the design decides before any value is read: whether it is
    refused, and its correction family (a main verdict's sub-experiment or declared
    experiment, numbered from 0; a secondary row's own family)."""
    held = fovs.groupby(CONDITION_COLUMN, sort=False)[REPEAT_COLUMN].agg(
        lambda repeats: sorted(set(repeats), key=identity_key)
    )
    entries = []
    for entry in table.to_dict("records"):
        mine, other = held[entry["condition"]], held[entry["reference"]]
        code, status = _refused(entry, [r for r in mine if r in other])
        entries.append({**entry, "code": code, "status": status, "held": [*mine, *other]})
    main = {e["condition"]: e["held"] for e in entries if e["kind"] == OWN and not e["code"]}
    numbers = declared(experiments(main), families)
    for entry in entries:
        if entry["kind"] == OWN:
            entry["family"] = numbers.get(entry["condition"])
    return entries


def unpaired_contrast(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    control: Mapping[str, Any] | None = None,
    contrasts: pd.DataFrame | None = None,
    scales: Mapping[str, str] | None = None,
    families: Mapping[Any, Any] | None = None,
    **common: Any,
) -> UnpairedContrast:
    """Each condition against its own control by Welch's t-test on the biological-repeat
    means, for a design the user declares unpaired (see the module).

    ``control`` names the one control, ``{"condition": "healthy"}``, or ``contrasts`` is a
    contrast table (``_control.CONTRAST_COLUMNS``): its ``own_control`` and ``vs_master_raw``
    rows are tested, its ``across_normalised`` rows need a paired design. ``scales`` are the
    declared scales (``Setup.scales``), ``families`` the declared correction families
    (``Setup.experiment``). ``common`` are the arguments of ``validate_input_tables``
    (``fov_col``, ``group_cols``, ``observation_unit``). The biological repeats are the
    ``repeat_group`` values, counted on each side; fields and cells are never counted."""
    features = list(column_names(features, "features"))
    if (control is None) == (contrasts is None):
        raise ValueError("give one of control and contrasts")
    if contrasts is not None:
        contrasts = check_contrast_table(contrasts)
    elif not isinstance(control, Mapping) or list(control) != [CONDITION_COLUMN]:
        raise ValueError(f"the control names one {CONDITION_COLUMN}, not {control!r}")
    names = control if contrasts is None else {CONDITION_COLUMN: table_conditions(contrasts)}
    if not any(REPEAT_GROUP_COLUMN in table.columns for table in (objects, fovs)):
        raise without_repeat_group()
    field = (common.get("fov_col"), common.get("group_cols"))
    objects, fovs, _, pairing = pair_by_repeat_group(
        objects, fovs, REPEAT_GROUP_COLUMN, CONDITION_COLUMN, names, field=field
    )
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **common)
    held = sorted(data.fovs[CONDITION_COLUMN].unique(), key=identity_key)
    entries = _designed(_comparisons(control, contrasts, held), data.fovs, families)
    means = _repeat_means(data, features)
    known = means[means["mean"].notna()]
    rows = []
    for feature in features:
        log = log_scale(data.feature_values(feature), (scales or {}).get(feature), repr(feature))
        mine = known[known["feature"] == feature]
        for entry in entries:
            sides = [mine[mine["condition"] == entry[c]] for c in ("condition", "reference")]
            tested = _tested(entry, sides, log)
            rows.append({"feature": feature, "family": entry["family"], **tested})
    tests = pd.DataFrame(rows).reindex(columns=TEST_COLUMNS)
    for _, block in tests.groupby(["kind", "family"], sort=False):
        tests.loc[block.index, "q"] = benjamini_hochberg(block["p"].to_numpy(float))
    settings = {
        ACQUISITION: acquisition_identity(data),
        "design": "unpaired",
        "features": features,
        "scales": dict(scales or {}),
        "declared_experiments": bool(families),
        "folders": dict(pairing.folders),
    }
    return UnpairedContrast(tests, means, settings)


def without_repeat_group() -> PairingRefused:
    """The refusal of an unpaired test on tables without ``repeat_group``."""
    return PairingRefused(
        WITHOUT_REPEAT_GROUP,
        f"the unpaired design compares biological repeats, and the tables have no "
        f"{REPEAT_GROUP_COLUMN!r} column to count them by; folder names are not read as "
        f"biological repeats. Add {REPEAT_GROUP_COLUMN!r} to the FOV table: one value per "
        "biological repeat (a patient, an animal, an independent experiment)",
    )


__all__ = [
    "FEW_REPEATS_PER_ARM",
    "MEAN_COLUMNS",
    "NEEDS_PAIRED_DESIGN",
    "NO_VARIANCE",
    "REPEAT_IN_BOTH_ARMS",
    "TEST_COLUMNS",
    "WITHOUT_REPEAT_GROUP",
    "UnpairedContrast",
    "unpaired_contrast",
    "without_repeat_group",
]
