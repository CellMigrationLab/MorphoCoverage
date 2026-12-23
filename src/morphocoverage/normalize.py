"""Normalise features to the control condition, repeat by repeat.

The mean-precision rule and the lab's Plot&Stats notebook express values relative to the
control: each value is divided by the mean of the control condition's objects
of the same repeat, so a treated mean of 1.2 reads as 20% above its own
repeat's control and repeats with different absolute levels become
comparable. ``normalize_to_control`` does exactly that for every feature
column asked for, and nothing else: it neither centres nor scales by a
standard deviation (that is ``transforms.Standardize``, fitted per group on
visible fields), and it never crosses repeats.

It is a retrospective preparation of the tables: it needs the control fields
of every repeat, so a live session, which sees one group at a time, runs on
raw values. A repeat without a control group raises, since normalising some
repeats and not others would mix scales inside one analysis; so does a control
mean that is zero (up to rounding), negative or undefined by missing values:
dividing by zero has no meaning, and dividing by a negative mean flips the
sign of every value, so a treated mean above its control would read as below
it (a signed feature such as a velocity or a log-ratio is compared raw). A
repeat column named explicitly but absent from the tables raises too, rather
than pooling the repeats; only the default, ``"repeat_group"`` (the repeats paired by their
repeat group, ``_repeat_groups``), may find no repeat column.
With ``leave_out_missing=True`` a repeat without control objects is not normalised
instead: its values are NaN, so the normalised views leave it out (the figures of a
dataset with several references, normalised to one of them, owner 2026-10-05).

A signed feature whose control mean happens to be positive is still
normalised, but ``normalize_to_control`` warns (``UserWarning``) whenever the
control objects hold negative values of a feature: such a feature has no
ratio scale, so a value divided by the control mean is not a multiple of the
control, and a control mean near zero inflates every value (a log-ratio with
control mean 0.05 and treated mean 0.3 reads "6 x control"). The same
sentence is in the result's ``attrs["normalization_note"]``, and
``control_means`` lists the features in its ``negative_features`` column
(``negative_values_sentence`` words it), so a report can state it beside
the values.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._binary_scale import stable_mean
from ._control import control_mask, control_text
from ._identity import is_among
from ._repeat_alias import refuse_repeat_alias
from ._repeat_groups import pair_by_repeat_group
from ._wording import listing
from .data_check import validate_input_tables
from .metadata import (
    MORPHOBRICKS_GROUP_COLUMNS,
    REPEAT_COLUMN,
    REPEAT_GROUP_COLUMN,
    column_names,
)
from .schema import ValidatedInput
from .statistics import mean_is_zero

CONTROL_MEAN = "control_mean"
METHODS = (CONTROL_MEAN,)


def _aligned(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    feature_cols: Sequence[str],
    fov_col: str | None,
    group_cols: Sequence[str] | None,
    observation_unit: str | None,
) -> ValidatedInput:
    """The validated tables, refused when validation changed the number of observation rows
    (the normalised values are aligned with ``objects`` row by row)."""
    data = validate_input_tables(
        objects,
        fovs=fovs,
        feature_cols=column_names(feature_cols, "feature_cols"),
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
    )
    if len(data.objects) != len(objects):
        raise ValueError("validation changed the number of object rows; cannot align the values")
    return data


def _repeat_column(given: str | None, repeat_col: str | None, columns: pd.Index) -> str | None:
    """The repeat column to use (``repeat_col``, from ``pair_by_repeat_group``): ``None`` for
    one implicit repeat.

    With the default, ``repeat_group``, the tables may have no repeat column (the whole table
    is then one repeat); a name ``given`` explicitly must be a column, since a misspelt one
    would otherwise pool every repeat silently.
    """
    if repeat_col is None or repeat_col in columns:
        return repeat_col
    if given == REPEAT_GROUP_COLUMN:
        return None
    raise ValueError(
        f"repeat_col {given!r} is not a column of the tables: name the column holding "
        "the repeats, or pass repeat_col=None to treat the whole table as one repeat"
    )


def control_mean_refusal(mean: float, values: np.ndarray) -> str | None:
    """Why a control mean cannot divide values, or ``None`` when it can: ``"undefined"``
    (not finite), ``"zero"`` (up to rounding, judged against the control ``values`` it came
    from) or ``"negative (m)"``. The one rule of every division by a control mean."""
    if not np.isfinite(mean):
        return "undefined"
    if mean_is_zero(mean, np.asarray(values, dtype=float)):
        return "zero"
    if mean < 0:
        return f"negative ({mean:.3g})"
    return None


def _refused_means(means: pd.Series, chosen: pd.DataFrame, feature_cols: Sequence[str]) -> list:
    """(feature, reason) for every control mean that cannot divide the values."""
    refused = []
    for column in feature_cols:
        reason = control_mean_refusal(means[column], chosen[column].to_numpy(dtype=float))
        if reason:
            refused.append((column, reason))
    return refused


def control_means(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    control: Mapping[str, Any],
    condition_col: str = MORPHOBRICKS_GROUP_COLUMNS[0],
    repeat_col: str | None = REPEAT_GROUP_COLUMN,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    leave_out_missing: bool = False,
) -> pd.DataFrame:
    """The mean of every feature over the control condition's objects, one row per repeat.

    ``control`` names the control condition by FOV-table value, for example
    ``{"condition": "MOCK"}``. Without a repeat column (or ``repeat_col=None``)
    the whole table is one repeat, labelled ``None``; a ``repeat_col`` named
    explicitly must be a column. Raises when a repeat has no control objects
    or a control mean is zero (up to rounding), negative or undefined
    (``control_mean_problem`` says so without raising).

    Each row holds ``biological_repeat``, ``control_objects`` (the number of control
    objects the means rest on: an object missing a feature's value is left
    out of that feature's mean, so with missing values this is the smallest
    count over the features), ``negative_features`` (the features whose
    control objects in that repeat include negative values, as a tuple; see
    the module docstring) and the mean of every feature. The former name
    ``repeat`` (a column, a key of ``control``, ``repeat_col``) is refused, naming
    ``biological_repeat``.
    """
    rows, problem = _control_rows(
        objects,
        fovs,
        feature_cols,
        control,
        condition_col,
        repeat_col,
        fov_col,
        group_cols,
        observation_unit,
        leave_out_missing,
    )
    if problem is None:
        return pd.DataFrame(rows)
    label, refused = problem
    if not refused:
        raise ValueError(
            f"no control objects {control_text(control)} in {label}: every repeat needs its "
            "control to be normalised; drop the repeat or turn normalisation off"
        )
    listed = ", ".join(f"{column!r} is {reason}" for column, reason in refused)
    named = ", ".join(repr(column) for column, _ in dict.fromkeys(refused))
    # What to do, in the arguments the caller sets (audit 10, C34).
    raise ValueError(
        f"the control mean in {label}: {listed}. Dividing by a zero or undefined mean "
        "has no meaning and dividing by a negative one flips the sign of the effect: "
        f"remove {named} from the features, or set normalize=None to compare every feature "
        "raw"
    )


def control_mean_problem(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    control: Mapping[str, Any],
    condition_col: str = MORPHOBRICKS_GROUP_COLUMNS[0],
    repeat_col: str | None = REPEAT_GROUP_COLUMN,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    leave_out_missing: bool = False,
) -> str | None:
    """Why these values cannot be normalised to the control, or ``None`` when they can.

    The first repeat without control objects or with a control mean that is
    zero, negative or undefined, in words: ``"in biological_repeat=R1, the
    control mean of 'x' is negative (-0.3)"``, the case ``control_means``
    raises for. Any other problem of the arguments or the tables raises as
    there, so a caller can decide up front whether a normalised view applies
    without hiding another error.
    """
    _, problem = _control_rows(
        objects,
        fovs,
        feature_cols,
        control,
        condition_col,
        repeat_col,
        fov_col,
        group_cols,
        observation_unit,
        leave_out_missing,
    )
    if problem is None:
        return None
    label, refused = problem
    if not refused:
        return f"{label} has no control objects"
    return _refused_text(label, refused)


def _refused_text(label: str, refused: Sequence[tuple[str, str]]) -> str:
    listed = listing([f"{column!r} is {reason}" for column, reason in refused])
    return f"in {label}, the control mean of {listed}"


def undivided_features(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    control: Mapping[str, Any],
    repeat_col: str | None = REPEAT_GROUP_COLUMN,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
) -> dict[str, str]:
    """Every feature whose control mean cannot divide its values in some repeat, with why
    (``control_mean_problem``'s words). Asked of all at once, then of those left after each
    repeat with refused means, never feature by feature. A repeat without control objects is
    not looked at: it stops every feature, not these."""
    found: dict[str, str] = {}
    left = list(feature_cols)
    while left:
        _, problem = _control_rows(
            objects,
            fovs,
            left,
            control,
            MORPHOBRICKS_GROUP_COLUMNS[0],
            repeat_col,
            fov_col,
            group_cols,
            observation_unit,
            leave_out_missing=True,
        )
        if problem is None or not problem[1]:
            break
        label, refused = problem
        found.update({c: _refused_text(label, [(c, why)]) for c, why in refused})
        left = [c for c in left if c not in found]
    return found


def _control_rows(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    feature_cols: Sequence[str],
    control: Mapping[str, Any],
    condition_col: str,
    repeat_col: str | None,
    fov_col: str | None,
    group_cols: Sequence[str] | None,
    observation_unit: str | None,
    leave_out_missing: bool = False,
) -> tuple[list[dict[str, Any]], tuple[str, list] | None]:
    """The rows of ``control_means``, and the first repeat that cannot be normalised (its
    label, and the refused means: none when it has no control objects), or ``None``."""
    group_cols = column_names(group_cols, "group_cols")  # read once: may be a generator
    refuse_repeat_alias(
        objects=objects,
        fovs=fovs,
        control=control,
        repeat_col=repeat_col,
        fov_col=fov_col,
        group_cols=group_cols,
    )
    if not isinstance(control, Mapping) or condition_col not in control:
        raise ValueError(f"control must name the condition column {condition_col!r}")
    # Each repeat's control is the control of its repeat group, never of a folder label (#617).
    objects, fovs, paired_col, _ = pair_by_repeat_group(
        objects, fovs, repeat_col, condition_col, control, field=(fov_col, group_cols)
    )
    data = validate_input_tables(
        objects,
        fovs=fovs,
        feature_cols=column_names(feature_cols, "feature_cols"),
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
    )
    attached = data.objects
    for column in control:
        if column not in attached.columns:
            raise ValueError(f"control names a column absent from the tables: {column!r}")
    repeat_col = _repeat_column(repeat_col, paired_col, attached.columns)
    is_control = control_mask(attached, control)
    repeats = attached[repeat_col] if repeat_col else pd.Series([None] * len(attached))
    rows = []
    for repeat in dict.fromkeys(repeats.tolist()):
        in_repeat = repeats.to_numpy() == repeat if repeat is not None else np.ones_like(is_control)
        chosen = attached.loc[in_repeat & is_control, list(data.feature_cols)]
        label = f"{repeat_col}={repeat}" if repeat_col else "the whole table"
        if chosen.empty and leave_out_missing:
            continue  # left out of the normalised values (NaN), as the caller asked
        if chosen.empty:
            return rows, (label, [])
        means = chosen.mean(axis=0, skipna=True)
        # A mean whose sum overflows is taken again without overflow (stable_mean): two
        # control values of 1e308 have the mean 1e308, never "undefined" (review bv, B2).
        for column in means.index[~np.isfinite(means.to_numpy(dtype=float))]:
            means[column] = stable_mean(chosen[column].dropna().to_numpy(dtype=float))
        refused = _refused_means(means, chosen, feature_cols)
        if refused:
            return rows, (label, refused)
        with_values = int(chosen.notna().sum(axis=0).min())
        negative = tuple(column for column in feature_cols if (chosen[column] < 0).any())
        rows.append(
            {
                REPEAT_COLUMN: repeat,
                "control_objects": with_values,
                "negative_features": negative,
                **means.to_dict(),
            }
        )
    if not rows:
        return rows, ("every repeat", [])
    return rows, None


def negative_values_sentence(means: pd.DataFrame) -> str | None:
    """The caution for features whose control holds negative values, or ``None`` without any.

    ``means`` is a ``control_means`` table; the sentence names the features
    and says why their normalised values are not multiples of the control.
    """
    features = list(dict.fromkeys(f for row in means["negative_features"] for f in row))
    if not features:
        return None
    return (
        f"the control objects hold negative values of {listing([repr(f) for f in features])}: "
        "a feature that can change sign has no ratio scale, so its value divided by the "
        "control mean is not a multiple of the control, and a control mean near zero "
        "inflates every value; compare such a feature raw"
    )


def normalize_to_control(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    control: Mapping[str, Any],
    condition_col: str = MORPHOBRICKS_GROUP_COLUMNS[0],
    repeat_col: str | None = REPEAT_GROUP_COLUMN,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    leave_out_missing: bool = False,
) -> pd.DataFrame:
    """A copy of ``objects`` with each feature divided by its repeat's control mean.

    Every other column, the row order and the index are kept, so the result
    replaces ``objects`` in any analysis. See ``control_means`` for the
    arguments and the errors. When the control objects hold negative values of
    a feature, the values are still divided but a ``UserWarning`` says why they
    are not multiples of the control, and ``attrs["normalization_note"]``
    keeps the sentence. A ``repeat`` column is refused (see ``control_means``).
    """
    group_cols = column_names(group_cols, "group_cols")  # read once: may be a generator
    refuse_repeat_alias(
        objects=objects,
        fovs=fovs,
        control=control,
        repeat_col=repeat_col,
        fov_col=fov_col,
        group_cols=group_cols,
    )
    # The divisors are found on the tables paired by repeat group (#617); the copy returned
    # keeps the caller's rows, index and folder labels.
    paired, paired_fovs, paired_col, _ = pair_by_repeat_group(
        objects, fovs, repeat_col, condition_col, control, field=(fov_col, group_cols)
    )
    means = control_means(
        paired,
        paired_fovs,
        feature_cols=feature_cols,
        control=control,
        condition_col=condition_col,
        repeat_col=repeat_col,
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
        leave_out_missing=leave_out_missing,
    )
    data = _aligned(paired, paired_fovs, feature_cols, fov_col, group_cols, observation_unit)
    attached = data.objects
    repeat_col = _repeat_column(repeat_col, paired_col, attached.columns)
    normalized = objects.copy()
    if repeat_col is None:
        divisors = means.iloc[[0] * len(objects)][list(data.feature_cols)].to_numpy()
    else:
        by_repeat = means.set_index(REPEAT_COLUMN)[list(data.feature_cols)]
        # A repeat left out (``leave_out_missing``) has no divisor: its values are NaN.
        divisors = by_repeat.reindex(attached[repeat_col].tolist()).to_numpy()
    values = objects[list(data.feature_cols)].to_numpy(dtype=float) / divisors
    normalized[list(data.feature_cols)] = values
    note = negative_values_sentence(means)
    if note is not None:
        # Normalised as asked, but the reader must know the ratios are not "x control".
        normalized.attrs["normalization_note"] = note
        warnings.warn(f"normalize_to_control: {note}.", UserWarning, stacklevel=2)
    return normalized


def normalize_to_own(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    own: Mapping[Any, Any],
    condition_col: str = MORPHOBRICKS_GROUP_COLUMNS[0],
    repeat_col: str | None = REPEAT_GROUP_COLUMN,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
) -> pd.DataFrame:
    """A copy of ``objects`` with each condition divided by the mean of its OWN control in
    its repeat (``own`` maps a condition to its control; a control mapped to itself reads 1),
    with several declared controls (owner, 2026-10-05). A condition ``own`` does not name,
    or held in a repeat without its control, is NaN there. Each control's means are
    ``control_means`` (its errors and cautions); the row order and index are kept."""
    group_cols = column_names(group_cols, "group_cols")  # read once: may be a generator
    control = {condition_col: [*own, *own.values()]}
    paired, paired_fovs, paired_col, _ = pair_by_repeat_group(
        objects, fovs, repeat_col, condition_col, control, field=(fov_col, group_cols)
    )
    data = _aligned(paired, paired_fovs, feature_cols, fov_col, group_cols, observation_unit)
    attached = data.objects
    given, repeat_col = repeat_col, _repeat_column(repeat_col, paired_col, attached.columns)
    repeats = attached[repeat_col].tolist() if repeat_col else [None] * len(attached)
    divisors = np.full((len(objects), len(feature_cols)), np.nan)
    conditions = attached[condition_col].to_numpy()
    notes = []
    for reference in dict.fromkeys(own.values()):
        means = control_means(
            paired,
            paired_fovs,
            feature_cols=feature_cols,
            control={condition_col: reference},
            condition_col=condition_col,
            repeat_col=given,
            fov_col=fov_col,
            group_cols=group_cols,
            observation_unit=observation_unit,
            leave_out_missing=True,
        )
        notes += [negative_values_sentence(means)]
        by_repeat = means.set_index(REPEAT_COLUMN)[list(data.feature_cols)]
        mine = is_among(conditions, [c for c, r in own.items() if r == reference])
        rows = [repeats[i] for i in np.flatnonzero(mine)]
        divisors[mine] = by_repeat.reindex(rows).to_numpy()
    normalized = objects.copy()
    normalized[list(data.feature_cols)] = (
        objects[list(data.feature_cols)].to_numpy(dtype=float) / divisors
    )
    note = next((n for n in notes if n), None)
    if note is not None:
        normalized.attrs["normalization_note"] = note
        warnings.warn(f"normalize_to_own: {note}.", UserWarning, stacklevel=2)
    return normalized


__all__ = [
    "CONTROL_MEAN",
    "METHODS",
    "control_mean_problem",
    "control_mean_refusal",
    "control_means",
    "negative_values_sentence",
    "normalize_to_control",
    "normalize_to_own",
    "undivided_features",
]
