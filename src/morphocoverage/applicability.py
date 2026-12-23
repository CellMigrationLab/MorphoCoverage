"""Only measured values count (owner, 2026-11-03; #603).

A feature brick may export, beside its tables, an **applicability** table: one row per value
that is not an ordinary measurement, with why. Its columns are the observation's identity
(as the observation table's), ``feature`` (the column), ``state`` (``undefined``,
``border_truncated``, ...), optionally ``detail`` and ``provider_id`` (the brick that says so).
A value with a row is either undefined (already missing) or a number that must not be read as a
measurement; ``measured_only`` makes both missing, so no analysis reads them, and counts them by
reason (``Measured.reasons``). A value without a row is kept to the last bit; nothing is imputed.

Refused (``ValueError``, every problem at once): a row that matches no observation, or an
identity that several observations share; a ``feature`` no table holds (``removed`` names those
the brick itself left out for having no value) or that two tables hold; two rows for one value; an
empty ``state``. A column left without any value is dropped and listed (``Measured.dropped``),
since no analysis can read it, and a feature table left without a column with it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._observation_keys import (
    IDENTITY_METADATA,
    missing_identity,
    observation_identity,
    observation_keys,
    shown_keys,
)
from ._wording import count, listing
from .metadata import empty_values

FEATURE, STATE, DETAIL, PROVIDER = "feature", "state", "detail", "provider_id"
REASON = [PROVIDER, STATE, DETAIL]
_SHOWN = 4


@dataclass(frozen=True)
class Measured:
    """The tables with the measured values alone (see the module).

    - ``objects`` and ``tables``: the observation table and the feature tables, copies when a
      value was left out, their rows and order unchanged;
    - ``reasons``: one row per ``provider_id``, ``state`` and ``detail``: ``values`` with that
      reason, how many of them were numbers (``numbers``) and in how many ``features``, the
      most frequent first;
    - ``unexplained``: the missing values of the feature tables that have no row;
    - ``dropped``: the feature columns left without any value.
    """

    objects: pd.DataFrame
    tables: dict[str, pd.DataFrame]
    reasons: pd.DataFrame
    unexplained: int
    dropped: tuple[str, ...]


def _text(column: pd.Series) -> pd.Series:
    """A reason's column as text, a missing one empty."""
    return column.astype(object).where(~np.asarray(empty_values(column), dtype=bool), "").map(str)


def _identity(
    rows: pd.DataFrame, objects: pd.DataFrame, identity: Sequence[str], problems: list[str]
) -> list[str]:
    """The identity columns ``rows`` is matched by: those of the observation table it holds
    (a cell's patches are named without its ``label_id``)."""
    named = [c for c in identity if c in rows.columns]
    lacking = [c for c in (FEATURE, STATE) if c not in rows.columns]
    if lacking:
        problems.append(f"it has no column {listing(lacking, 2)}")
    if not named:
        problems.append(f"it has none of the columns that name an observation: {list(identity)}")
    elif observation_keys(objects, named).duplicated().any():
        without = [c for c in identity if c not in named]
        problems.append(f"it needs the column {listing(without, 6)} to name one observation")
    return named


def _holders(
    rows: pd.DataFrame,
    columns: Mapping[str, Sequence[str]],
    removed: Collection[str],
    problems: list[str],
) -> dict[str, str]:
    """Per feature of ``rows``, the table that holds it (not those the brick removed)."""
    holders: dict[str, str] = {}
    unknown = []
    for feature in rows[FEATURE].drop_duplicates():
        found = [name for name, held in columns.items() if feature in held]
        if len(found) > 1:
            problems.append(f"{feature!r} is a column of {listing(found, 4)}: name it once")
        elif found:
            holders[feature] = found[0]
        elif feature not in removed:
            unknown.append(repr(feature))
    if unknown:
        problems.append(f"no table holds the feature {listing(unknown, _SHOWN)}")
    return holders


def _row_problems(rows: pd.DataFrame, keys: pd.Series, observed: pd.Series) -> list[str]:
    """Rows that match no observation, name one value twice, or give no state."""
    problems = []
    extra = keys[~keys.isin(observed)]
    if len(extra):
        said = shown_keys(extra)
        problems.append(f"{count(len(extra), 'row')} matching no observation ({said})")
    twice = pd.DataFrame({"key": keys, FEATURE: rows[FEATURE]}).duplicated()
    if twice.any():
        said = shown_keys(keys[twice])
        problems.append(f"{count(int(twice.sum()), 'value')} given more than once ({said})")
    if (rows[STATE] == "").any():
        problems.append(f"{count(int((rows[STATE] == '').sum()), 'row')} without a state")
    return problems


def _left_out(
    table: pd.DataFrame, own: pd.DataFrame, at: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """``table`` with the values of ``own`` missing, ``at`` giving each observation's position
    in it; and, per row of ``own``, whether its value was a number."""
    table = table.copy()
    was_number = pd.Series(False, index=own.index)
    for feature, part in own.groupby(FEATURE, sort=False):
        positions = at.loc[part["key"]].to_numpy()
        values = table[feature].to_numpy(dtype="float64", na_value=np.nan, copy=True)
        was_number.loc[part.index] = ~np.isnan(values[positions])
        values[positions] = np.nan
        table[feature] = values
    return table, was_number


def measured_only(
    objects: pd.DataFrame,
    tables: Mapping[str, pd.DataFrame],
    applicability: pd.DataFrame,
    *,
    fovs: pd.DataFrame | None = None,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    removed: Collection[str] = (),
) -> Measured:
    """``objects`` and its feature ``tables`` (name to table) with every value that has a row in
    ``applicability`` missing, and why, counted (see the module). ``fovs``, ``fov_col`` and
    ``group_cols`` name the fields as ``attach_feature_tables`` reads them; ``removed`` the
    features the brick left out of its tables, whose rows are counted alone."""
    identity = observation_identity(objects, fovs, fov_col=fov_col, group_cols=group_cols)
    not_features = {*identity, *IDENTITY_METADATA}
    held = {"the observation table": objects, **tables}
    columns = {name: [c for c in t.columns if c not in not_features] for name, t in held.items()}
    rows = applicability.reset_index(drop=True)
    problems: list[str] = []
    named = _identity(rows, objects, identity, problems)
    if not problems:
        problems += missing_identity("it", rows, named)
    if problems:
        raise ValueError(f"the applicability table cannot be read: {'; '.join(problems)}")
    rows = rows.assign(**{c: _text(rows[c]) if c in rows else "" for c in REASON})
    rows["key"] = observation_keys(rows, named)
    holders = _holders(rows, columns, removed, problems)
    problems += _row_problems(rows, rows["key"], observation_keys(objects, named))
    if problems:
        raise ValueError(f"the applicability table cannot be read: {'; '.join(problems)}")
    rows["table"] = rows[FEATURE].map(holders)
    rows["number"] = False
    for name, own in rows.groupby("table", sort=False):
        table = held[name]
        at = pd.Series(np.arange(len(table)), index=observation_keys(table, named))
        held[name], rows.loc[own.index, "number"] = _left_out(table, own, at)
    return _measured(held, columns, rows)


def _measured(
    held: dict[str, pd.DataFrame], columns: Mapping[str, Sequence[str]], rows: pd.DataFrame
) -> Measured:
    """The result: columns the rows emptied dropped, the reasons counted."""
    named = set(rows.loc[rows["table"].notna(), FEATURE])
    missing = sum(int(held[name][columns[name]].isna().sum().sum()) for name in held)
    unexplained = missing - int(rows["table"].notna().sum())
    dropped = []
    for name, table in list(held.items()):
        empty = [c for c in columns[name] if c in named and table[c].isna().all()]
        dropped += empty
        held[name] = table.drop(columns=empty)
        if empty and len(empty) == len(columns[name]) and name != "the observation table":
            del held[name]
    grouped = rows.groupby(REASON, sort=False)
    reasons = pd.DataFrame(
        {
            "values": grouped.size(),
            "numbers": grouped["number"].sum().astype(int),
            "features": grouped[FEATURE].nunique(),
        }
    )
    reasons = reasons.sort_values("values", ascending=False, kind="stable").reset_index()
    objects = held.pop("the observation table")
    return Measured(objects, held, reasons, unexplained, tuple(dropped))


__all__ = ["Measured", "measured_only"]
