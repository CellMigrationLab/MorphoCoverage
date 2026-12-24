"""Do cells of one class differ from cells of another in the same fields?

A class is a property of each observation, called upstream: a cell type, a marker state
(Ki67-positive or not). It is never a feature, a field, a repeat or a condition, so the fields and
their counts stay as they are: every field holds observations of several classes.

``class_contrast`` compares each class with a reference class, one condition at a time, **field by
field**: the difference is taken inside each field that holds both classes, then averaged over the
fields of a biological repeat (``_within_fields`` says how the fields weigh). A field that holds
one of the two classes gives no difference; ``fields_one_class`` counts these. A class that is
commoner in dense or bright fields therefore gains nothing from it. It answers twice, as
``feature_discovery`` does for conditions:

- **The cells imaged** (exploratory, with one or two biological repeats too): Cohen's d inside the
  fields, and a test that shuffles the classes inside each field only. The repeats count alike;
  one too small to say much (``contrast_cells.sparse``) is left out of it.
- **Across repeats**: in each biological repeat, the class against the reference, a fold change when
  every value of the feature is positive or it is declared a ratio, else a difference
  (``statistics.log_scale``); then the paired t-test on these (``statistics.paired_t``) with its
  95% interval, from ``MIN_REPEATS`` biological repeats that hold both classes. n is the number of
  biological repeats, never of fields or cells.

The size of a difference need not equal the one that ``feature_discovery`` or the report gives:
those pool the cells of all the fields of a repeat, so they also hold what differs between fields.

Each kind of p-value is corrected (Benjamini-Hochberg) over every feature, class and condition of
the call, and ``evidence_level`` reads the two together. Because both classes come from the same
repeat, conditions need not share their repeats: each condition is read alone. The classes' shares
(``composition``) are described, not tested. A field without a class counts as a zero for its share.

Two limits hold for every result. A class made from a marker differs in that marker, and in what the
marker's stain leaks into, by construction: name those features in ``defined_by`` and they are
shown, not tested, and leave the correction. And inside a field, a class may still sit where the
cells are crowded or the light is uneven: the comparison cannot tell this from the class.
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
from .._seeds import group_rng
from .._statistics_roles import (
    DESCRIBED_ONLY,
    EVIDENCE_COLUMN,
    EXPLORATORY_SCREEN,
    NOT_A_CANDIDATE,
    REPRODUCIBLE,
    evidence_level,
)
from .._style import table as text_table
from .._style import wrap
from .._too_few import TOO_FEW, too_few_values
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
    ALPHA,
    benjamini_hochberg,
    log_scale,
    paired_t,
    repeat_effect,
    repeat_values,
)
from ._refine import refined
from ._within_fields import Pairs, field_means, field_test
from .contrast_cells import sparse
from .contrast_repeats import MIN_REPEATS, untested_reason

N_PERMUTATIONS = 9999  # the shuffles of the cell-level test, as in ``discovery``

# Columns that say where an observation comes from, so never its class.
_WHERE = {
    *MORPHOBRICKS_SHARED_COLUMNS,
    *MORPHOBRICKS_FOV_CANDIDATES,
    *WITHIN_FOV_METADATA_COLUMNS,
}
FEW_REPEATS = f"fewer than {MIN_REPEATS} biological repeats hold both classes"
NO_SHARED_FIELD = "no field holds both classes"
NO_SPREAD = "the values do not vary inside the fields, or each field holds one cell of each class"
DEFINES_THE_CLASS = "the classes were made from this feature"
TEST_COLUMNS = [
    "feature",
    "condition",
    "class",
    "reference",
    "fields",
    "fields_one_class",
    "d",
    "p_cells",
    "q_cells",
    "cells_status",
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
    EVIDENCE_COLUMN,
]
REPEAT_COLUMNS = [
    "feature",
    "condition",
    REPEAT_COLUMN,
    "class",
    "fields",
    "fields_one_class",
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
    """Each class against the reference class, inside each field that holds both.

    - ``tests``: one row per feature, condition and class (``TEST_COLUMNS``): the ``fields`` that
      hold both classes and those that hold one of them (``fields_one_class``); the exploratory
      comparison of the cells (``d``, ``p_cells``, the corrected
      ``q_cells`` and ``cells_status``); the biological repeats, in how many the class is higher or
      lower, the scale (``values``: ``normalised`` for a fold change, else ``raw``), the ``effect``
      with its 95% interval, ``p``, the corrected ``q`` and a ``status`` (``ok``, or why there is no
      p); and the ``evidence_level``, in the words of ``feature_discovery``.
    - ``by_repeat``: the fields, the two means, each field weighing the same in both, and the
      effect in each biological repeat (``REPEAT_COLUMNS``), over the fields that hold both.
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
) -> tuple[pd.DataFrame, dict[Any, dict[Any, Pairs]]]:
    """Each class's mean and the reference's in every repeat, over the fields that hold a value of
    both, with the effect; and each comparison's cells by repeat."""
    rows, sides = [], {}
    position = fov_positions(data, data.fovs)
    for feature, log in logs.items():
        values = data.feature_values(feature)
        for condition, repeat, mine, _ in members:
            mine = mine[~np.isnan(values[mine])]
            at, held, kind = position[mine], values[mine], labels[mine]
            for name in others:
                of_class, base = np.unique(at[kind == name]), np.unique(at[kind == reference])
                shared = np.intersect1d(of_class, base)
                alone = len(of_class) + len(base) - 2 * len(shared)
                kept = np.isin(at, shared) & ((kind == name) | (kind == reference))
                pairs = Pairs(held[kept], kind[kept] == name, at[kept])
                means, effect = field_means(pairs), np.nan
                by_repeat = sides.setdefault((feature, condition, name), {})
                if len(shared):
                    effect = repeat_values([means[0]], [means[1]], log)[2]
                    by_repeat[repeat] = pairs
                n_class = int(pairs.is_class.sum())
                sizes = len(shared), alone, n_class, len(pairs.values) - n_class
                rows.append((feature, condition, repeat, name, *sizes, *means, effect))
    return pd.DataFrame(rows, columns=REPEAT_COLUMNS), sides


def _tested(block: pd.DataFrame, log: bool) -> dict[str, Any]:
    """The paired test of one feature, condition and class over its repeats."""
    both = block[block["effect"].notna()]
    if both.empty:
        nothing = dict.fromkeys(("effect", "ci_low", "ci_high", "p"), np.nan)
        counts = dict.fromkeys(("fields", "repeats", "higher", "lower"), 0)
        scale = "normalised" if log else "raw"
        alone = {"fields_one_class": int(block["fields_one_class"].sum())}
        return {**counts, **alone, "values": scale, **nothing, "status": NO_SHARED_FIELD}
    means = (both[c].to_numpy(dtype=float) for c in ("mean", "reference_mean"))
    values, compared, effect = repeat_values(*means, log)
    p = paired_t(compared) if len(both) >= MIN_REPEATS else np.nan
    reason = untested_reason(len(both), p)
    interval = repeat_effect(values, compared)
    return {
        "fields": int(block["fields"].sum()),
        "fields_one_class": int(block["fields_one_class"].sum()),
        "repeats": len(both),
        "higher": int((compared > 0).sum()),
        "lower": int((compared < 0).sum()),
        "values": values,
        "effect": effect,
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "p": p,
        "status": "ok" if reason is None else FEW_REPEATS if len(both) < MIN_REPEATS else reason,
    }


def _cells(
    repeats: Mapping[Any, Pairs], log: bool, rng: np.random.Generator
) -> tuple[dict[str, Any], Any]:
    """The exploratory comparison of the cells of one test, and what ``refined`` may rerun. On the
    fold-change scale each value is divided by its repeat's mean of the reference."""
    found = {"d": np.nan, "p_cells": np.nan, "permutations": np.nan}
    if not repeats:
        return {**found, "cells_status": NO_SHARED_FIELD}, None
    by_t = {r: pairs.values[pairs.is_class] for r, pairs in repeats.items()}
    by_c = {r: pairs.values[~pairs.is_class] for r, pairs in repeats.items()}
    if too_few_values(by_t, by_c):
        return {**found, "cells_status": TOO_FEW}, None
    small = {r for side in (by_t, by_c) for r in sparse({r: len(x) for r, x in side.items()})}
    kept = {r: pairs for r, pairs in repeats.items() if r not in small} or dict(repeats)
    if log:
        kept = {r: p._replace(values=p.values / field_means(p)[1]) for r, p in kept.items()}
    d, p, rerun = field_test(kept, N_PERMUTATIONS, rng)
    found |= {"d": d, "p_cells": p, "permutations": N_PERMUTATIONS}
    return {**found, "cells_status": "ok" if np.isfinite(p) else NO_SPREAD}, rerun


def _corrected(
    tests: pd.DataFrame, retests: Mapping[int, Any], defined_by: Sequence[str], seed: int
) -> pd.DataFrame:
    """Both corrections over the whole call and the evidence level; a feature the classes were made
    from keeps its description, without a test."""
    named = tests["feature"].isin(defined_by)
    tests.loc[named, ["p", "p_cells", "permutations"]] = np.nan
    tests.loc[named, ["status", "cells_status"]] = DEFINES_THE_CLASS

    def again(index: int) -> np.random.Generator:
        row = tests.loc[index, ["feature", "condition", "class"]].to_dict()
        return group_rng(seed, {**row, "test": "refined"})

    one_family = pd.Series(0, index=tests.index)
    tests["p_cells"], _ = refined(
        tests["p_cells"], one_family, tests["permutations"], retests, again
    )
    tests["q_cells"] = benjamini_hochberg(tests["p_cells"].to_numpy(dtype=float))
    tests["q"] = benjamini_hochberg(tests["p"].to_numpy(dtype=float))
    not_run = tests["cells_status"].eq(TOO_FEW)
    passes = tests["q_cells"].le(ALPHA)
    confirmed = (passes | not_run) & tests["q"].le(ALPHA)
    level = evidence_level(passes, confirmed, not_run, tests["repeats"].ge(MIN_REPEATS))
    tests[EVIDENCE_COLUMN] = level.mask(named | tests["fields"].eq(0), DESCRIBED_ONLY)
    return tests


def class_contrast(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    class_col: str,
    class_reference: Any,
    defined_by: Sequence[str] = (),
    scales: Mapping[str, str] | None = None,
    random_state: int = 0,
    **common: Any,
) -> ClassContrast:
    """Each class of ``class_col`` against ``class_reference`` inside each field that holds both,
    one condition at a time (see the module).

    An observation without a class is left out and counted. ``defined_by`` names the ``features``
    the classes were made from: shown, never tested. ``scales`` declares a feature's scale
    (``"ratio"`` or ``"difference"``, as ``Setup.scales``). ``common`` are the arguments of
    ``validate_input_tables`` (``fov_col``, ``group_cols``, ``observation_unit``). To compare the
    *conditions* for one class, keep that class's rows and the whole FOV table, and run
    ``report``."""
    features = list(column_names(features, "features"))
    defined_by = list(column_names(defined_by, "defined_by")) if len(defined_by) else []
    if unknown := [f for f in defined_by if f not in features]:
        raise ValueError(f"defined_by names no declared feature: {listing(unknown, 6)}")
    _checked_column(objects, class_col, features)
    objects, fovs, _ = named_by_id(objects, fovs)
    data = validate_input_tables(objects, fovs=fovs, feature_cols=features, **common)
    absent = [c for c in (CONDITION_COLUMN, REPEAT_COLUMN) if c not in data.fovs]
    if absent:
        raise ValueError(f"comparing classes needs {listing(absent)} in the tables")
    others = _classes(data, class_col, class_reference)
    labels = data.observations[class_col].astype(object).to_numpy(copy=True)
    labels[pd.isna(labels)] = None  # pandas' own missing value cannot be compared with a class
    members = _members(data)
    logs = {f: log_scale(data.feature_values(f), (scales or {}).get(f), repr(f)) for f in features}
    by_repeat, sides = _by_repeat(data, members, labels, others, class_reference, logs)
    rows, retests = [], {}
    keys = ["feature", "condition", "class"]
    for key, block in by_repeat.groupby(keys, sort=False):
        named = dict(zip(keys, key, strict=True))
        log = logs[named["feature"]]
        cells, retests[len(rows)] = _cells(sides[key], log, group_rng(random_state, named))
        across = _tested(block, log)
        rows.append({**named, "reference": class_reference, **across, **cells})
    tests = _corrected(pd.DataFrame(rows), retests, defined_by, random_state)
    settings = {
        ACQUISITION: acquisition_identity(data),
        "class_col": class_col,
        "class_reference": class_reference,
        "classes": [class_reference, *others],
        "features": features,
        "defined_by": defined_by,
        "scales": dict(scales or {}),
        "random_state": random_state,
        "without_class": int(pd.isna(labels).sum()),
        "observation_unit": data.observation_unit,
        "observation_unit_declared": data.observation_unit_declared,
    }
    shares = _shares(data, members, labels, [class_reference, *others])
    return ClassContrast(tests.reindex(columns=TEST_COLUMNS), by_repeat, shares, settings)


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
    level = row[EVIDENCE_COLUMN]
    if row["cells_status"] in (DEFINES_THE_CLASS, NO_SHARED_FIELD):
        return f"not tested: {row['cells_status']}"
    if level == REPRODUCIBLE:
        return "reproducible across repeats"
    if level == EXPLORATORY_SCREEN and row["repeats"] < MIN_REPEATS:
        return f"differs here ({EXPLORATORY_SCREEN})"
    if level == EXPLORATORY_SCREEN:
        return f"differs here ({EXPLORATORY_SCREEN}), not shown to be reproducible"
    return "no clear difference" if level == NOT_A_CANDIDATE else level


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
                    row["fields"],
                    row["fields_one_class"],
                    f"{row['d']:.2f}" if np.isfinite(row["d"]) else "–",
                    p_value(row["q_cells"]) if np.isfinite(row["q_cells"]) else "–",
                    f"{row['higher']} of {row['repeats']}",
                    change(row["effect"], row["values"]),
                    interval,
                    p_value(row["q"]) if np.isfinite(row["q"]) else "–",
                    _reading(row),
                )
            )
        heads = ("condition", "class", "fields with both", "with one", "d", "q cells", "higher in")
        heads = (*heads, "change", "95% interval", "q repeats", "")
        lines += ["", f"{feature}:", text_table(rows, heads, align="llrrrr")]
    return lines


def _text(result: ClassContrast) -> str:
    """``ClassContrast.summary``."""
    settings = result.settings
    one, units = observation_words(settings)
    lines = [
        wrap(
            f"Classes of {settings['class_col']}, each against {settings['class_reference']}, "
            "compared inside each field that holds both, then averaged over the fields of a "
            "biological repeat. A field with one of them gives no difference. d and q cells "
            f"compare the {units} imaged, which is "
            f"{EXPLORATORY_SCREEN}; q repeats is the paired t-test on the means of the biological "
            "repeats that hold both. Higher in: how many of these repeats have the higher mean in "
            "the class."
        ),
        "",
        *_share_lines(result, units),
    ]
    if left := settings["without_class"]:
        lines.append(wrap(f"Left out, without a class: {count(left, one, units)}.", 2))
    lines += _test_lines(result)
    notes = []
    if result.tests["repeats"].between(1, MIN_REPEATS - 1).any():
        notes.append(
            f"With 1 or 2 biological repeats, the comparison of the {units} imaged shows which "
            "features are worth following. To know whether a difference is reproducible, image at "
            f"least {MIN_REPEATS} biological repeats that hold both classes."
        )
    if not settings["defined_by"]:
        notes.append(
            "A class made from a marker differs in that marker by construction: name such features "
            "in defined_by, so that they are not tested."
        )
    notes.append(
        "The report pools the cells of all fields, so its size of a difference can be another. "
        "Inside a field, a class may still sit where the cells are crowded: look at the images. "
        "The shares are described, not tested."
    )
    return "\n".join([*lines, *(line for note in notes for line in ("", wrap(note)))])


__all__ = [
    "REPEAT_COLUMNS",
    "SHARE_COLUMNS",
    "TEST_COLUMNS",
    "ClassContrast",
    "class_contrast",
]
