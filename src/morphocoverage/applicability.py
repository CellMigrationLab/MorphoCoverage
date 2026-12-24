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
the brick itself left out for having no value) or that two tables hold; two rows for one value;
an empty ``state``; a marked feature table that does not hold every observation once. A column
left without any value is dropped and listed (``Measured.dropped``), since no analysis can read
it, and a feature table left without a column with it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._observation_keys import (
    IDENTITY_METADATA,
    match_problems,
    missing_identity,
    observation_identity,
    observation_keys,
    observed_keys,
    shown_keys,
)
from ._within_identity import absent_identity_text, duplicate_identity_text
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


def _check_marked(
    objects: pd.DataFrame,
    tables: Mapping[str, pd.DataFrame],
    identity: Sequence[str],
    marked: Collection[str],
) -> None:
    """Refuse a marked feature table that does not hold every observation once, as
    ``attach_feature_tables`` does."""
    observed = observed_keys(objects, identity, duplicate_identity_text())
    problems = []
    for name in (n for n in tables if n in marked):
        absent = [c for c in identity if c not in tables[name].columns]
        if absent:
            problems.append(absent_identity_text(name, absent, identity))
        else:
            problems += match_problems(name, tables[name], identity, observed)[0]
    if problems:
        raise ValueError("the feature tables cannot be used: " + "; ".join(problems))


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
    _check_marked(objects, tables, identity, set(rows["table"].dropna()))
    rows["number"] = False
    for name, own in rows.groupby("table", sort=False):
        table = held[name]
        at = pd.Series(np.arange(len(table)), index=observation_keys(table, named))
        held[name], rows.loc[own.index, "number"] = _left_out(table, own, at)
    return _measured(held, columns, rows)


def _holds_numbers(column: pd.Series) -> bool:
    """Whether a column can be a feature: numbers, at least one of them (an empty column, such as
    a file name nobody filled in, is read as numbers too)."""
    numbers = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
    return bool(numbers and column.notna().any())


def _measured(
    held: dict[str, pd.DataFrame], columns: Mapping[str, Sequence[str]], rows: pd.DataFrame
) -> Measured:
    """The result: columns the rows emptied dropped, the reasons counted."""
    named = set(rows.loc[rows["table"].notna(), FEATURE])
    missing = sum(
        int(table[c].isna().sum())
        for name, table in held.items()
        for c in columns[name]
        if c in named or _holds_numbers(table[c])
    )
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
