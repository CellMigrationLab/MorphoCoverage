"""Features with many missing values, in the analyses that read every feature at once (private).

The maps, the populations, the separation, unusual observations and the whole-table tests
need every value of an observation, so one measurement undefined for some of them (a texture
on an object a few pixels wide) would take those observations out, and bias what is left
towards the larger ones. The rule (owner, 2026-12-22): a feature with no value for more than
``MAX_MISSING`` of the observations of the analysis (all of them, never per condition) is left
out of these analyses and named with its share, and the observations stay. At exactly that
share it is kept, and an observation still missing a value is left out and counted.

- A feature the user named is never left out: it is kept, and what it costs is said
  (``missing_notes``). Named are the readout and ``Setup.features``, but for
  ``Setup.unnamed_features``: those taken whole, every column a scan or an explainable table
  offered. The columns of the other feature tables are never named one by one.
- The shares are read on the values as given, once, when the tables are attached
  (``with_left_out``, by ``_feature_space.attached``), and recorded in
  ``Setup.left_out_features``. Every analysis reads the features through ``read_together``.
- The tests feature by feature read every feature, each on its own values. Novelty, the
  fingerprint and the live session read the columns they were declared with.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from .._wording import count, listing, percent, percent_fine, rate
from ..metadata import CONDITION_COLUMN
from ..schema import validate_input_tables

# The largest share of the observations a feature may have no value for (owner, 2026-12-22).
MAX_MISSING = 0.01
READERS = (
    "the analyses that read every feature at once (the maps, the populations, the separation, "
    "unusual observations, the whole-table tests)"
)
_NAMED = 12  # the features a sentence names; Setup.left_out_features holds them all


def _often_missing(objects: pd.DataFrame, columns: Sequence[str]) -> dict[str, float]:
    """The share of ``objects`` without a value, of each of ``columns`` above ``MAX_MISSING``."""
    present = [c for c in dict.fromkeys(columns) if c in objects.columns]
    shares = objects[present].isna().mean()
    return {c: float(s) for c, s in shares.items() if s > MAX_MISSING}


def table_columns(setup: Any) -> list[str]:
    """Every other (non-explainable) table's columns, in the order declared."""
    return [c for columns in (setup.feature_tables or {}).values() for c in columns]


def with_left_out(objects: pd.DataFrame, setup: Any) -> Any:
    """``setup`` with the features the rule leaves out on ``objects`` (``left_out_features``:
    each with its share; ``None`` without any)."""
    unnamed = set(setup.unnamed_features) - {setup.readout}
    droppable = [*(c for c in setup.features if c in unnamed), *table_columns(setup)]
    left = _often_missing(objects, droppable) or None
    if left == setup.left_out_features:
        return setup
    kept = copy.copy(setup)
    object.__setattr__(kept, "left_out_features", left)
    return kept


def _without(
    tables: Mapping[str, tuple[str, ...]] | None, left: Mapping[str, float]
) -> dict[str, tuple[str, ...]] | None:
    """``tables`` without the columns of ``left``, nor a table that has no other."""
    kept = {n: tuple(c for c in cols if c not in left) for n, cols in (tables or {}).items()}
    return {n: cols for n, cols in kept.items() if cols} or None


def read_together(setup: Any) -> Any:
    """``setup`` as the analyses that read every feature at once see it: without
    ``left_out_features``. A view to read the features from, never a declaration to run."""
    left = setup.left_out_features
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
        f"has no value for more than {rate(MAX_MISSING)} of the {units} "
        f"({_shares(setup.left_out_features or {})}). When the same {units} miss every column, "
        f"take these {units} out of the tables; else give a table whose columns have values"
    )


def _shares(left: Mapping[str, float]) -> str:
    """``radial_cv_2of4 (4.2%) and mean_frac_2of4 (1.3%)``, the most often missing first."""
    ranked = sorted(left.items(), key=lambda item: -item[1])
    return listing([f"{name} ({percent_fine(share)})" for name, share in ranked], _NAMED)


def left_out_line(setup: Any) -> str:
    """The features left out, with their shares, in one sentence; empty without any."""
    left = setup.left_out_features
    if not left:
        return ""
    text = (
        f"{count(len(left), 'feature')} left out of {READERS}, with no value for more than "
        f"{rate(MAX_MISSING)} of the {setup.unit_words}, which stay: {_shares(left)}."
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
    notes = [left_out_line(setup)] if setup.left_out_features else []
    view = read_together(setup)
    named = _often_missing(objects, view.columns) if len(view.columns) > 1 else {}
    if named:
        cost = int(objects[list(named)].isna().any(axis=1).sum())
        notes.append(
            f"Kept although more than {rate(MAX_MISSING)} of the {units} have no value, as the "
            f"Setup names them: {_shares(named)}. This costs {READERS} "
            f"{count(cost, unit, units)} of {len(objects)} ({percent(cost / len(objects))}); "
            f"without these features they would keep them."
        )
    tables: dict[str, Sequence[Any]] = {"the explainable features": view.columns}
    tables.update(view.feature_tables or {})
    for name, columns in tables.items():
        if len(columns) < 2 or not objects[list(columns)].isna().to_numpy().any():
            continue
        data = validate_input_tables(objects, fovs=fovs, feature_cols=columns, **setup.common)
        lost = data.objects[list(columns)].isna().any(axis=1)
        notes.append(
            f"{count(int(lost.sum()), unit, units)} with a missing value of {name} left out of "
            f"these analyses{_by_condition(data.objects, lost)}."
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
    "dropped_reason",
    "left_out_line",
    "missing_notes",
    "read_together",
    "refuse_nothing_left",
    "table_columns",
    "with_left_out",
]
