"""Features with many missing values, in the analyses that read every feature at once (private).

The maps, the populations, the separation, unusual observations and the whole-table tests
need every value of an observation, so one measurement undefined for some of them (a texture
on an object a few pixels wide) would take those observations out, and bias what is left
towards the larger ones. The rule (owner, 2026-12-22): a feature with no value for more than
``MAX_MISSING`` of the observations measured in its table (never per condition) is left
out of these analyses and named with its share, and the observations stay. At exactly that
share it is kept, and an observation still missing a value is left out and counted.

- The share is read table by table (the observation table's own features are one), over the
  observations with a value of at least one of the table's columns: one with none (no
  embedding at all) was not measured there, which says nothing of a measurement. It is left
  out of what reads the table and counted apart (``_unmeasured``). In a table of one column
  the empty value is the measurement, so the share is over every observation.
- A feature the user named is never left out: it is kept, and what it costs is said
  (``missing_notes``). Named are the readout and ``Setup.features``, but for
  ``Setup.unnamed_features``: those taken whole, every column a scan or an explainable table
  offered, and those found by the start of their names (``TakenByPrefix``). The
  columns of the other feature tables are never named one by one.
- The shares are read on the values as given, once, when the tables are attached
  (``with_left_out``, by ``_feature_space.attached``), and recorded in
  ``Setup.left_out_features``. Every analysis reads the features through ``read_together``.
- The tests feature by feature read every feature, each on its own values. Novelty, the
  fingerprint and the live session read the columns they were declared with.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, Self

import pandas as pd

from .._wording import count, listing, percent, percent_fine, rate
from ..metadata import CONDITION_COLUMN
from ..schema import validate_input_tables

# The largest share of the observations measured in its table that a feature may have no
# value for (owner, 2026-12-22).
MAX_MISSING = 0.01
READERS = (
    "the analyses that read every feature at once (the maps, the populations, the separation, "
    "unusual observations, the whole-table tests)"
)
_NAMED = 12  # the features a sentence names; Setup.left_out_features holds them all


class TakenByPrefix(tuple[str, ...]):
    """Features found by the start of their names (``notebook_steps.features_by_prefix``): a
    tuple of columns with ``unnamed``, those whose full name was not typed. A ``Setup`` given
    it as ``features`` takes ``unnamed_features`` from it; a plain tuple made from it (a slice,
    a sum) has lost the mark, so its columns count as named."""

    unnamed: tuple[str, ...]

    def __new__(cls, columns: Sequence[str] = (), unnamed: Sequence[str] = ()) -> Self:
        taken = super().__new__(cls, columns)
        taken.unnamed = tuple(unnamed)
        return taken


def _tables(setup: Any) -> dict[str, list[str]]:
    """Every feature table's columns as declared, by the name a sentence gives it: the
    observation table's own features first, then each explainable and each other table."""
    explainable = setup.explainable_tables or {}
    inside = {c for columns in explainable.values() for c in columns}
    own = "the observation table's features" if explainable else "the explainable features"
    tables = {own: [c for c in setup.columns if c not in inside]}
    tables.update({n: list(cols) for n, cols in explainable.items()})
    tables.update({n: list(cols) for n, cols in (setup.feature_tables or {}).items()})
    return {name: columns for name, columns in tables.items() if columns}


def _unmeasured(objects: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """The observations without any value in a table's ``columns``; none for one column, whose
    empty value is the measurement."""
    if len(columns) < 2:
        return pd.Series(False, index=objects.index)
    return objects[list(columns)].isna().all(axis=1)


def _often_missing(objects: pd.DataFrame, setup: Any) -> dict[str, float]:
    """Each feature's share of missing values above ``MAX_MISSING``, among the observations
    measured in its table (see the module)."""
    found: dict[str, float] = {}
    for columns in _tables(setup).values():
        present = [c for c in columns if c in objects.columns]
        shares = objects.loc[~_unmeasured(objects, present), present].isna().mean()
        found.update({c: float(s) for c, s in shares.items() if s > MAX_MISSING})
    return found


def table_columns(setup: Any) -> list[str]:
    """Every other (non-explainable) table's columns, in the order declared."""
    return [c for columns in (setup.feature_tables or {}).values() for c in columns]


def with_left_out(objects: pd.DataFrame, setup: Any) -> Any:
    """``setup`` with the features the rule leaves out on ``objects`` (``left_out_features``:
    each with its share; ``None`` without any). With ``normalize``, those no control mean can
    divide (``constant_features``) are left out too, named or not (owner, 23 December 2026)."""
    unnamed = set(setup.unnamed_features) - {setup.readout}
    droppable = {*(c for c in setup.features if c in unnamed), *table_columns(setup)}
    often = _often_missing(objects, setup)
    left = {c: share for c, share in often.items() if c in droppable}
    if setup.normalize is not None:
        left = {**dict.fromkeys(constant_features(objects, setup), 0.0), **left}
    left = left or None
    if left == setup.left_out_features:
        return setup
    kept = copy.copy(setup)
    object.__setattr__(kept, "left_out_features", left)
    return kept


def constant_features(objects: pd.DataFrame, setup: Any) -> dict[str, str]:
    """The explainable features that are 0, or one same negative value, in every observation,
    each in words: no control mean divides them and no grouping reads them (owner, 23 December
    2026). Never the readout, which is what the report answers with, nor a feature with another
    value or a missing one; one same positive value divides."""
    columns = [c for c in setup.columns if c != setup.readout and c in objects.columns]
    values = objects[columns]
    low, high = values.min(), values.max()
    found = {}
    for column in low.index[(low == high) & (high <= 0) & values.notna().all()]:
        value = float(low[column]) or 0.0  # never "-0"
        why = ", so its control mean is negative" if value < 0 else ""
        found[column] = f"{value:.3g} in every {setup.unit_word}{why}"
    return found


def not_read(objects: pd.DataFrame, setup: Any) -> dict[str, float]:
    """The features that never decide how the others are read (owner, 23 December 2026), as
    ``left_out_features`` holds them: those left out, and the ``constant_features``."""
    constant = dict.fromkeys(constant_features(objects, setup), 0.0)
    return {**constant, **(setup.left_out_features or {})}


def _without(
    tables: Mapping[str, tuple[str, ...]] | None, left: Mapping[str, float]
) -> dict[str, tuple[str, ...]] | None:
    """``tables`` without the columns of ``left``, nor a table that has no other."""
    kept = {n: tuple(c for c in cols if c not in left) for n, cols in (tables or {}).items()}
    return {n: cols for n, cols in kept.items() if cols} or None


def read_together(setup: Any, left: Mapping[str, float] | None = None) -> Any:
    """``setup`` as the analyses that read every feature at once see it: without
    ``left_out_features`` (or only those of ``left``). A view to read the features from, never a
    declaration to run."""
    left = setup.left_out_features if left is None else left
    if not left:
        return setup
    view = copy.copy(setup)
    object.__setattr__(view, "features", tuple(c for c in setup.features if c not in left))
    for name in ("feature_tables", "explainable_tables"):
        object.__setattr__(view, name, _without(getattr(setup, name), left))
    return view


def refuse_nothing_left(setup: Any) -> None:
    """Refuse (``ValueError``) a Setup without explainable features whose every column of the
    other tables is left out: there is nothing to read."""
    view = read_together(setup)
    if view.columns or view.feature_tables:
        return
    units = setup.unit_words
    raise ValueError(
        f"no feature is left to read: every column of {listing(list(setup.feature_tables or {}))} "
        f"has no value for more than {rate(MAX_MISSING)} of the {units} measured there "
        f"({_shares(setup.left_out_features or {})}); give a table whose columns have values"
    )


def _shares(left: Mapping[str, float]) -> str:
    """``radial_cv_2of4 (4.2%) and mean_frac_2of4 (1.3%)``, the most often missing first."""
    ranked = sorted(left.items(), key=lambda item: -item[1])
    return listing([f"{name} ({percent_fine(share)})" for name, share in ranked], _NAMED)


def left_out_line(setup: Any) -> str:
    """The features left out, with their shares, in one sentence; empty without any."""
    left = {c: share for c, share in (setup.left_out_features or {}).items() if share > 0}
    if not left:
        return ""
    text = (
        f"{count(len(left), 'feature')} left out of {READERS}, with no value for more than "
        f"{rate(MAX_MISSING)} of the {setup.unit_words} measured in their table, which stay: "
        f"{_shares(left)}."
    )
    remaining = read_together(setup).feature_tables or {}
    gone = [name for name in setup.feature_tables or {} if name not in remaining]
    if gone:
        text += f" No column of {listing(gone)} is left, so they do not read it."
    return text


def _by_condition(rows: pd.DataFrame, lost: pd.Series) -> str:
    """The observations ``lost`` in each condition, the largest share first, so a loss mostly
    in one condition shows: ``drug 12 of 300 (4%), ctrl 0 of 600 (0%)``."""
    if CONDITION_COLUMN not in rows or rows[CONDITION_COLUMN].nunique() < 2:
        return ""
    found = lost.groupby(rows[CONDITION_COLUMN], sort=False).agg(["sum", "size", "mean"])
    found = found.sort_values("mean", ascending=False, kind="stable")
    each = [
        f"{c} {r['sum']:.0f} of {r['size']:.0f} ({percent(r['mean'])})" for c, r in found.iterrows()
    ]
    return f": {listing(each, 8)}"


def missing_notes(objects: pd.DataFrame, fovs: pd.DataFrame, setup: Any) -> list[str]:
    """What missing values take out of the analyses that read every feature at once, for the
    notes the answers are read with: the features left out, the features named in the Setup
    and kept above the share with what they cost, and the observations still left out, per
    table and condition."""
    unit, units = setup.unit_word, setup.unit_words
    left = left_out_line(setup)
    notes = [left] if left else []
    view = read_together(setup)
    several = len(view.columns) + len(table_columns(view)) > 1
    often = _often_missing(objects, setup)
    named = {c: share for c, share in often.items() if c in view.columns}
    if named and several:
        others = [c for c in view.columns if c not in named]
        lost = objects[list(named)].isna().any(axis=1) & objects[others].notna().all(axis=1)
        cost = int(lost.sum())
        notes.append(
            f"Kept although more than {rate(MAX_MISSING)} of the {units} measured in their table "
            f"have no value, as the "
            f"Setup names them: {_shares(named)}. This costs {READERS} "
            f"{count(cost, unit, units)} of {len(objects)} ({percent(cost / len(objects))}); "
            f"without these features they would keep them."
        )
    read = {*view.columns, *table_columns(view)}
    for name, columns in _tables(setup).items():
        kept = [c for c in columns if c in read]
        if not several or not kept or not objects[kept].isna().to_numpy().any():
            continue
        rows = validate_input_tables(
            objects, fovs=fovs, feature_cols=columns, **setup.common
        ).objects
        unmeasured = _unmeasured(rows, columns)
        partly = rows[kept].isna().any(axis=1) & ~unmeasured
        for lost, words in (
            (unmeasured, f"without any value of {name}, not measured there,"),
            (partly, f"with a missing value of {name}"),
        ):
            if lost.any():
                notes.append(
                    f"{count(int(lost.sum()), unit, units)} {words} left out of these analyses"
                    f"{_by_condition(rows, lost)}."
                )
    return notes


def dropped_reason(
    values: pd.DataFrame, raw: pd.DataFrame, columns: Sequence[str], setup: Any
) -> str:
    """Why observations with every raw value of ``columns`` have none in ``values`` (audit 8):
    an explainable feature normalised without the own control, a table's repeat with no
    condition to centre on; empty when none is."""
    reasons = []
    for part, why in (
        ([c for c in columns if c in setup.columns], "no own control"),
        ([c for c in columns if c not in setup.columns], "no condition to centre on"),
    ):
        if part and (values[part].isna().any(axis=1) & raw[part].notna().all(axis=1)).any():
            reasons.append(why)
    return " or ".join(reasons)


__all__ = [
    "MAX_MISSING",
    "TakenByPrefix",
    "constant_features",
    "dropped_reason",
    "left_out_line",
    "missing_notes",
    "not_read",
    "read_together",
    "refuse_nothing_left",
    "table_columns",
    "with_left_out",
]
