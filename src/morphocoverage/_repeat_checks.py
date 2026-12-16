"""The repeat group of every folder, checked before anything is paired (private).

``_checked_groups`` reads ``repeat_group`` beside ``biological_repeat`` and refuses
(``PairingRefused``, by code) what cannot be paired without a guess: no column, a field
without a value, a value that is not one label, a folder in two groups, a group holding two
folders of one condition, tables that disagree, and repeat groups carried by the observation
table alone that do not name every folder of the FOV table (a field acquired without
observations has no known group, and its folder label is not one).

Split out of ``_repeat_groups`` (module docstring there), which re-exports the codes;
shared-private: used by ``_repeat_groups``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._condition_ids import (
    PairingRefused,
    _by_name,
    _listed,
    refuse_not_labels,
    refuse_uncovered,
)
from ._repeat_alias import refuse_repeat_alias
from .metadata import REPEAT_COLUMN, REPEAT_GROUP_COLUMN, empty_values

# Why a pairing is refused, by code (``PairingRefused.code``).
ABSENT = "repeat_group_absent"
EMPTY = "repeat_group_empty"
SPLIT = "repeat_group_split"
MERGED = "repeat_group_merged"
DISAGREES = "repeat_group_disagrees"
NO_SOURCE = "repeat_group_without_biological_repeat"
INVALID = "repeat_group_invalid"
INCOMPLETE = "repeat_group_incomplete"
FOLDER_PAIRING = "repeat_col_pairs_by_folder_label"
# A table holding the column the exploratory screen keeps the repeat folders under (ChatGPT
# review cd, B4): refused before anything is computed, by the check and the run alike.
SCREEN_COLUMN = "repeat_folder_column_held"
# What a merged repeat group breaks in a paired design; a declared unpaired design says what it
# breaks there instead (``_unpaired_declared.uncounted``).
ONE_FOLDER = ": a repeat group holds at most one folder per condition, "
_BY_GROUP = (
    f"repeats are paired by their confirmed repeat group ({REPEAT_GROUP_COLUMN!r}), never by "
    f"the folder label in {REPEAT_COLUMN!r}"
)


def _checked_groups(
    objects: pd.DataFrame, fovs: pd.DataFrame, condition_col: str
) -> dict[tuple[Any, Any], Any]:
    """The repeat group of every ``(condition, folder label)``, checked (``repeat_groups``)."""
    refuse_repeat_alias(objects=objects, fovs=fovs)
    if REPEAT_COLUMN not in fovs.columns:
        if REPEAT_GROUP_COLUMN in fovs.columns:
            raise PairingRefused(
                NO_SOURCE,
                f"the FOV table has a {REPEAT_GROUP_COLUMN!r} column but no {REPEAT_COLUMN!r} "
                "column: the FOV key keeps the source folder label of each repeat beside its "
                f"repeat group; add the {REPEAT_COLUMN!r} column",
            )
        return {}
    keys = [c for c in (condition_col,) if c in fovs.columns] + [REPEAT_COLUMN]
    source = fovs
    if REPEAT_GROUP_COLUMN not in fovs.columns and {REPEAT_COLUMN, REPEAT_GROUP_COLUMN} <= set(
        objects.columns
    ):
        # The observation table may carry it alone; its folders' groups are read there.
        source = objects
    if REPEAT_GROUP_COLUMN not in source.columns:
        raise PairingRefused(
            ABSENT,
            f"the FOV table has no {REPEAT_GROUP_COLUMN!r} column, so the biological repeats "
            f"cannot be paired across conditions: {_BY_GROUP}. Add a {REPEAT_GROUP_COLUMN!r} "
            "column, the same value for the folders that are one biological repeat (the "
            "MorphoBricks export writes it from the experiment description; in a table of your "
            f"own, set it to {REPEAT_COLUMN!r} only where the folder labels are the repeats; "
            "the entry on a feature table declares that with the line "
            f"{REPEAT_GROUP_COLUMN} = '<the {REPEAT_COLUMN} column>' in [entry.columns])",
        )
    # Not one label (a list, a tuple): refused before anything is grouped by it (bx B4).
    refuse_not_labels(_by_name(objects, fovs), REPEAT_GROUP_COLUMN, INVALID)
    if source is objects:
        _refuse_unnamed_keys(objects, keys)
    _refuse_empty(source, keys)
    groups = _groups_of(source, keys)
    if source is objects:  # every acquired folder, the ones without observations too (bx B2)
        refuse_uncovered(fovs, keys, _folders(groups, keys), REPEAT_GROUP_COLUMN, INCOMPLETE)
    _refuse_merged(groups, keys)
    if source is fovs and REPEAT_GROUP_COLUMN in objects.columns:
        _refuse_disagreeing(objects, keys, groups)
    return groups


def _refuse_unnamed_keys(objects: pd.DataFrame, keys: list[str]) -> None:
    """Refuse repeat groups carried by an observation table that does not hold the folder's
    whole key (the condition is in the FOV table alone and cannot be attached): which
    folder of the FOV table a group belongs to would be a guess."""
    lacking = [c for c in keys if c not in objects.columns]
    if lacking:
        raise PairingRefused(
            INCOMPLETE,
            f"the observation table alone carries {REPEAT_GROUP_COLUMN!r}, without "
            f"{_listed(lacking)} beside it, so the repeat group of each folder of the FOV "
            f"table is not known: add the {REPEAT_GROUP_COLUMN!r} column to the FOV table, a "
            "value in every field",
        )


def _folders(groups: dict[tuple[Any, Any], Any], keys: list[str]) -> list[tuple[Any, ...]]:
    """The folders ``groups`` holds, each as the values of ``keys``."""
    return [key if len(keys) == 2 else key[1:] for key in groups]


def _refuse_empty(fovs: pd.DataFrame, keys: list[str]) -> None:
    """Refuse fields without a repeat group: their repeat is unknown."""
    empty = empty_values(fovs[REPEAT_GROUP_COLUMN])
    if empty.any():
        first = fovs.loc[empty, keys].iloc[0]
        where = ", ".join(f"{c} {first[c]!r}" for c in keys)
        raise PairingRefused(
            EMPTY,
            f"{int(empty.sum())} of the {len(fovs)} fields have no {REPEAT_GROUP_COLUMN!r} "
            f"value (the first: {where}), so their biological repeat is unknown: {_BY_GROUP}; "
            "fill it in for every field",
        )


def _groups_of(fovs: pd.DataFrame, keys: list[str]) -> dict[tuple[Any, Any], Any]:
    """The repeat group of each folder (``keys``: condition and label); a folder in two
    groups is refused."""
    found: dict[tuple[Any, Any], list[Any]] = {}
    for row in fovs[[*keys, REPEAT_GROUP_COLUMN]].drop_duplicates().itertuples(index=False):
        values = tuple(row)
        key = (values[0], values[1]) if len(keys) == 2 else (None, values[0])
        found.setdefault(key, []).append(values[-1])
    for (condition, label), groups in found.items():
        if len(groups) > 1:
            raise PairingRefused(
                SPLIT,
                f"the folder {label!r}{_of(condition)} is in {len(groups)} repeat groups "
                f"({_listed(groups)}): a folder belongs to exactly one biological repeat, so "
                f"its fields cannot be paired; give each folder one {REPEAT_GROUP_COLUMN!r}",
            )
    return {key: groups[0] for key, groups in found.items()}


def _refuse_merged(groups: dict[tuple[Any, Any], Any], keys: list[str]) -> None:
    """Refuse a repeat group that holds two folders of one condition: which of them pairs
    with the other conditions' folder is ambiguous."""
    folders: dict[tuple[Any, Any], list[Any]] = {}
    for (condition, label), group in groups.items():
        folders.setdefault((condition, group), []).append(label)
    for (condition, group), labels in folders.items():
        if len(labels) > 1:
            raise PairingRefused(
                MERGED,
                f"the repeat group {group!r} holds {len(labels)} folders{_of(condition)} "
                f"({_listed(labels)}){ONE_FOLDER}"
                "so which of them pairs with the other conditions is ambiguous; give each "
                "folder its own repeat group, or merge the folders",
            )


def _refuse_disagreeing(
    objects: pd.DataFrame, keys: list[str], groups: dict[tuple[Any, Any], Any]
) -> None:
    """Refuse an observation table whose ``repeat_group`` differs from the FOV table's."""
    held = [c for c in keys if c in objects.columns]
    if held != keys:
        return  # the observations take their repeat from the FOV table
    rows = objects[[*keys, REPEAT_GROUP_COLUMN]].drop_duplicates()
    for values in rows.itertuples(index=False):
        values = tuple(values)
        key = (values[0], values[1]) if len(keys) == 2 else (None, values[0])
        if key in groups and str(groups[key]) != str(values[-1]):
            raise PairingRefused(
                DISAGREES,
                f"the observation table puts the folder {key[1]!r}{_of(key[0])} in repeat "
                f"group {values[-1]!r} and the FOV table in {groups[key]!r}: give both tables "
                f"the same {REPEAT_GROUP_COLUMN!r}",
            )


def _of(condition: Any) -> str:
    """`` of condition 'CTRL'`` (empty without a condition column)."""
    return "" if condition is None else f" of condition {condition!r}"


__all__ = [
    "ABSENT",
    "DISAGREES",
    "EMPTY",
    "FOLDER_PAIRING",
    "INCOMPLETE",
    "INVALID",
    "MERGED",
    "NO_SOURCE",
    "ONE_FOLDER",
    "SPLIT",
]
