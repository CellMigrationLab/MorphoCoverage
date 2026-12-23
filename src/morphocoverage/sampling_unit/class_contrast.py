"""Do cells of one class differ from cells of another in the same fields?

A class is a property of each observation, called upstream: a cell type, a marker state
(Ki67-positive or not). It is never a feature, a field, a repeat or a condition, so the fields and
their counts stay as they are: every field holds observations of several classes.

``class_contrast`` compares each class with a reference class, one condition at a time:

- in each biological repeat, the mean of the class's observations against the mean of the
  reference's, from the same fields: a fold change when every value of the feature is positive or
  it is declared a ratio, else a difference (``statistics.log_scale``);
- across repeats, the paired t-test on these (``statistics.paired_t``) with its 95% interval, from
  ``MIN_REPEATS`` biological repeats that hold both classes. n is the number of biological repeats,
  never of fields or cells;
- the p-values are corrected together (Benjamini-Hochberg, ``q``) over every feature, class and
  condition of the call.

Because both classes come from the same repeat, conditions need not share their repeats: each
condition is read alone. The classes' shares (``composition``) are described, not tested. A field
without a class counts as a zero for its share, and gives no value for its features.

Two limits hold for every result. A class defined by a marker differs in that marker, and in what
the marker's stain leaks into, by construction. And when a class sits in some fields only, a
difference between fields reads as one between classes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._acquisition import ACQUISITION, acquisition_identity
from .._frozen import owned
from .._identity import check_labels, identity_key
from .._repeat_groups import named_by_id
from .._style import table as text_table
from .._style import wrap
from .._wording import change, count, listing, p_value, percent
from ..metadata import (
    CONDITION_COLUMN,
    MORPHOBRICKS_FOV_CANDIDATES,
    MORPHOBRICKS_SHARED_COLUMNS,
    REPEAT_COLUMN,
    WITHIN_FOV_METADATA_COLUMNS,
    column_names,
)
from ..schema import (
    ValidatedInput,
    fov_positions,
    observation_words,
    validate_input_tables,
)
from ..statistics import (
    benjamini_hochberg,
    log_scale,
    paired_t,
    repeat_effect,
    repeat_values,
    stable_mean,
)
from .contrast_repeats import MIN_REPEATS, untested_reason

ALPHA = 0.05
# Columns that say where an observation comes from, so never its class.
_WHERE = {
    *MORPHOBRICKS_SHARED_COLUMNS,
    *MORPHOBRICKS_FOV_CANDIDATES,
    *WITHIN_FOV_METADATA_COLUMNS,
}
FEW_REPEATS = f"fewer than {MIN_REPEATS} biological repeats hold both classes"
TEST_COLUMNS = [
    "feature",
    "condition",
    "class",
    "reference",
    "repeats",
    "higher",
    "lower",
    "values",
    "effect",
    "ci_low",
    "ci_high",
    "p",
    "q",
    "status",
]
REPEAT_COLUMNS = [
    "feature",
    "condition",
    REPEAT_COLUMN,
    "class",
    "observations",
    "reference_observations",
    "mean",
    "reference_mean",
    "effect",
]
SHARE_COLUMNS = [
    "condition",
    REPEAT_COLUMN,
    "class",
    "observations",
    "share",
    "fields_with",
    "fields",
]


@owned("tests", "by_repeat", "composition", "settings")
@dataclass(frozen=True)
class ClassContrast:
    """Each class against the reference class within the same fields.

    - ``tests``: one row per feature, condition and class (``TEST_COLUMNS``): the biological
      repeats that hold both classes, in how many the class is higher or lower, the scale
      (``values``: ``normalised`` for a fold change, else ``raw``), the ``effect`` with its 95%
      interval, ``p``, the corrected ``q``, and a ``status`` (``ok``, or why there is no p).
    - ``by_repeat``: the means and the effect in each biological repeat (``REPEAT_COLUMNS``).
    - ``composition``: each class's observations and share in each repeat, and the fields that
      hold it (``SHARE_COLUMNS``); described, never tested.
    - ``settings``: the classes, the features, the observations without a class, the unit and the
      acquisition."""

    tests: pd.DataFrame
    by_repeat: pd.DataFrame
    composition: pd.DataFrame
    settings: dict[str, Any]

    def summary(self) -> str:
        """The classes' shares, the comparisons and what they cannot say."""
        return _text(self)


def _classes(data: ValidatedInput, class_col: str, reference: Any) -> list[Any]:
    """The classes beside the reference, in a fixed order; a column that cannot be read as classes
    is refused."""
    values = data.observations[class_col]
    check_labels("the observation table", data.observations.loc[values.notna()], class_col)
    held = sorted(values.dropna().unique(), key=identity_key)
    if len({str(v) for v in held}) < len(held):
        raise ValueError(
            f"{class_col!r} holds classes of different types that read alike, for example 1 and "
            "'1'; write every class as text"
        )
    if reference not in held:
        raise ValueError(
            f"class_reference {reference!r} is not a class of {class_col!r}; it holds "
            f"{listing([repr(v) for v in held], 8)}"
        )
    others = [v for v in held if v != reference]
    if not others:
        raise ValueError(f"{class_col!r} holds one class, {reference!r}: nothing to compare")
    return others


def _checked_column(objects: pd.DataFrame, class_col: str, features: Sequence[str]) -> None:
    """Refuse a class column that is absent, a feature, or a column with a meaning of its own."""
    if not isinstance(class_col, str) or class_col not in objects.columns:
        raise ValueError(f"class_col names no column of the observation table: {class_col!r}")
    if class_col in features:
        raise ValueError(f"{class_col!r} is the class: it cannot also be a feature")
    if class_col in _WHERE:
        raise ValueError(
            f"{class_col!r} says where an observation comes from, not what class it is; name a "
            "column of the observations' classes"
        )


def _members(data: ValidatedInput) -> list[tuple[Any, Any, np.ndarray, int]]:
    """Each condition and biological repeat: its observations' rows and its number of fields."""
    keys = [CONDITION_COLUMN, REPEAT_COLUMN]
    fields = data.fovs.reset_index(drop=True).groupby(keys, sort=False).indices
    position = fov_positions(data, data.fovs)
    order = sorted(fields, key=lambda key: tuple(identity_key(part) for part in key))
    return [
        (*key, np.flatnonzero(np.isin(position, fields[key])), len(fields[key])) for key in order
    ]


def _shares(
    data: ValidatedInput, members: list, labels: np.ndarray, classes: list[Any]
) -> pd.DataFrame:
    """Each class's share of the classified observations, per condition and repeat."""
    position = fov_positions(data, data.fovs)
    known = pd.notna(labels)
    rows = []
    for condition, repeat, mine, n_fields in members:
        mine = mine[known[mine]]
        for name in classes:
            of_class = mine[labels[mine] == name]
            share = len(of_class) / len(mine) if len(mine) else np.nan
            held = len(np.unique(position[of_class]))
            rows.append((condition, repeat, name, len(of_class), share, held, n_fields))
    return pd.DataFrame(rows, columns=SHARE_COLUMNS)


def _by_repeat(
    data: ValidatedInput,
    members: list,
    labels: np.ndarray,
    others: list[Any],
    reference: Any,
    logs: Mapping[str, bool],
) -> pd.DataFrame:
    """Each class's mean and the reference's in every repeat, with the effect where both have
    values."""
    rows = []
    for feature, log in logs.items():
        values = data.feature_values(feature)
        for condition, repeat, mine, _ in members:
            mine = mine[~np.isnan(values[mine])]
            base = values[mine[labels[mine] == reference]]
            for name in others:
                of_class = values[mine[labels[mine] == name]]
                means = stable_mean(of_class), stable_mean(base)
                effect = np.nan
                if len(of_class) and len(base):
                    effect = repeat_values([means[0]], [means[1]], log)[2]
                sizes = len(of_class), len(base)
                rows.append((feature, condition, repeat, name, *sizes, *means, effect))
    return pd.DataFrame(rows, columns=REPEAT_COLUMNS)


def _tested(block: pd.DataFrame, log: bool) -> dict[str, Any]:
    """The paired test of one feature, condition and class over its repeats."""
    both = block[block["effect"].notna()]
    means = (both[c].to_numpy(dtype=float) for c in ("mean", "reference_mean"))
    values, compared, effect = repeat_values(*means, log)
    p = paired_t(compared) if len(both) >= MIN_REPEATS else np.nan
    reason = untested_reason(len(both), p)
    interval = repeat_effect(values, compared)
    return {
        "repeats": len(both),
        "higher": int((compared > 0).sum()),
        "lower": int((compared < 0).sum()),
        "values": values,
        "effect": effect if len(both) else np.nan,
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "p": p,
        "status": "ok" if reason is None else FEW_REPEATS if len(both) < MIN_REPEATS else reason,
    }


def class_contrast(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    class_col: str,
    class_reference: Any,
    scales: Mapping[str, str] | None = None,
    **common: Any,
) -> ClassContrast:
    """Each class of ``class_col`` against ``class_reference`` in the same fields, one condition
    at a time, the biological repeat as the replicate (see the module).

    An observation without a class is left out and counted. ``scales`` declares a feature's scale
    (``"ratio"`` or ``"difference"``, as ``Setup.scales``). ``common`` are the arguments of
    ``validate_input_tables`` (``fov_col``, ``group_cols``, ``observation_unit``). To compare the
    *conditions* for one class, keep that class's rows and the whole FOV table, and run
    ``report``."""
    features = list(column_names(features, "features"))
    _checked_column(objects, class_col, features)
    objects, fovs, _ = named_by_id(objects, fovs)
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **common)
    absent = [c for c in (CONDITION_COLUMN, REPEAT_COLUMN) if c not in data.fovs]
    if absent:
        raise ValueError(f"comparing classes needs {listing(absent)} in the tables")
    others = _classes(data, class_col, class_reference)
    labels = data.observations[class_col].astype(object).to_numpy()
    members = _members(data)
    logs = {f: log_scale(data.feature_values(f), (scales or {}).get(f), repr(f)) for f in features}
    by_repeat = _by_repeat(data, members, labels, others, class_reference, logs)
    rows = []
    keys = ["feature", "condition", "class"]
    for (feature, condition, name), block in by_repeat.groupby(keys, sort=False):
        named = {"feature": feature, "condition": condition, "class": name}
        rows.append({**named, "reference": class_reference, **_tested(block, logs[feature])})
    tests = pd.DataFrame(rows).reindex(columns=TEST_COLUMNS)
    tests["q"] = benjamini_hochberg(tests["p"].to_numpy(dtype=float))
    settings = {
        ACQUISITION: acquisition_identity(data),
        "class_col": class_col,
        "class_reference": class_reference,
        "classes": [class_reference, *others],
        "features": features,
        "scales": dict(scales or {}),
        "without_class": int(pd.isna(labels).sum()),
        "observation_unit": data.observation_unit,
        "observation_unit_declared": data.observation_unit_declared,
    }
    shares = _shares(data, members, labels, [class_reference, *others])
    return ClassContrast(tests, by_repeat, shares, settings)


def _share_lines(result: ClassContrast, units: str) -> list[str]:
    """Each class's share over a condition's repeats: the median, the lowest and the highest."""
    rows = []
    for (condition, name), block in result.composition.groupby(["condition", "class"], sort=False):
        share = block["share"].dropna()
        spread = "–"
        if len(share):
            low, high = percent(share.min()), percent(share.max())
            spread = f"{percent(share.median())} ({low} to {high})"
        held = f"{block['fields_with'].sum()} of {block['fields'].sum()}"
        rows.append((condition, name, int(block["observations"].sum()), spread, held))
    heads = ("condition", "class", units, "share, over repeats", "fields with it")
    return [text_table(rows, heads, align="llrll")]


def _reading(row: Mapping[str, Any]) -> str:
    """What a comparison found, in words."""
    if row["status"] != "ok":
        return f"not tested: {row['status']}"
    return "significant across repeats" if row["q"] <= ALPHA else "not significant across repeats"


def _test_lines(result: ClassContrast) -> list[str]:
    """The comparisons, a table per feature."""
    lines = []
    for feature, block in result.tests.groupby("feature", sort=False):
        rows = []
        for row in block.to_dict("records"):
            interval = "–"
            if np.isfinite(row["ci_low"]):
                ends = (change(row[c], row["values"]) for c in ("ci_low", "ci_high"))
                interval = " to ".join(ends)
            rows.append(
                (
                    row["condition"],
                    f"{row['class']} / {row['reference']}",
                    row["repeats"],
                    f"{row['higher']} higher, {row['lower']} lower",
                    change(row["effect"], row["values"]),
                    interval,
                    p_value(row["p"]) if np.isfinite(row["p"]) else "–",
                    p_value(row["q"]) if np.isfinite(row["q"]) else "–",
                    _reading(row),
                )
            )
        heads = ("condition", "class", "n", "repeats", "change", "95% interval", "p", "q", "")
        lines += ["", f"{feature}:", text_table(rows, heads, align="llr")]
    return lines


def _text(result: ClassContrast) -> str:
    """``ClassContrast.summary``."""
    settings = result.settings
    one, units = observation_words(settings)
    lines = [
        wrap(
            f"Classes of {settings['class_col']}, each against {settings['class_reference']} in "
            "the same fields. n: the biological repeats that hold both."
        ),
        "",
        *_share_lines(result, units),
    ]
    if left := settings["without_class"]:
        lines.append(wrap(f"Left out, without a class: {count(left, one, units)}.", 2))
    lines += _test_lines(result)
    limits = (
        "A class defined by a marker differs in that marker by construction. If a class sits in "
        "some fields only, a difference between fields also shows here: look at the fields that "
        "hold it. The shares are described, not tested."
    )
    return "\n".join([*lines, "", wrap(limits)])


__all__ = [
    "REPEAT_COLUMNS",
    "SHARE_COLUMNS",
    "TEST_COLUMNS",
    "ClassContrast",
    "class_contrast",
]
