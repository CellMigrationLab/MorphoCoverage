"""The outlined cells per field of a condition and its control, when far apart (private; owner,
25 December 2026).

Cells that got no outline are missing from every table, and the cells that are left can differ
from the control's for that reason alone. Two drugs of a public Cell Painting set leave about 13
cells per field against 144, and nothing beside "Do the features differ between conditions?" said
so. It is a description, not a test: no p, no interval, and the answer's marker does not change.

**When it is said** (``lost_cells``): the average number of cells per field, over the fields of
the biological repeats that hold both, is at least ``FAR`` times lower or higher than the
control's, and it is so on the same side in every one of these repeats. Fields acquired without
a cell count. Only for individual outlined objects (``OBJECT_LIKE_UNITS``), several to a field:
the number of patches, slices or tracks per field is no such sign, and a table with one cell or
fewer per field on both sides gives no number per field.

It is part of the answer of its condition (``_said``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from .._control import VS
from .._observation_units import OBJECT_LIKE_UNITS

FAR = 2.0


def _side(rows: pd.DataFrame) -> float:
    return float(rows["objects"].sum() / rows["fields"].sum())


def _pair(mine: pd.DataFrame, control: pd.DataFrame, repeat: str | None) -> tuple | None:
    """``(cells per field, the control's)`` when far apart, else None."""
    shared: list[Any] = []
    if repeat is not None:
        shared = [r for r in mine[repeat] if r in set(control[repeat])]
    if shared:
        mine, control = (side[side[repeat].isin(shared)] for side in (mine, control))
    cells, others = _side(mine), _side(control)
    low, high = sorted((cells, others))
    if high <= 1 or high < FAR * low:
        return None
    for r in shared:
        one, other = (_side(side[side[repeat] == r]) for side in (mine, control))
        if one == other or (one < other) != (cells < others):
            return None
    return cells, others


def lost_cells(results: Mapping[str, Any]) -> dict[Any, tuple[Any, Any, float, float]]:
    """The conditions whose cells per field are far from their own control's: ``(condition,
    control, cells per field, the control's)`` by condition (see the module)."""
    overview, contrast = results.get("overview"), results.get("contrast")
    if overview is None or contrast is None or not len(contrast.table):
        return {}
    layout, named = overview.layout, overview.settings
    condition, repeat = named["condition_col"], named["repeat_col"]
    if condition is None or named.get("observation_unit") not in OBJECT_LIKE_UNITS:
        return {}
    found = {}
    pairs = contrast.table[["condition", "control_condition"]].drop_duplicates()
    for name, control in pairs.itertuples(index=False):
        own = str(name).split(VS)[0] if VS in str(name) else name
        sides = [layout[layout[condition] == side] for side in (own, control)]
        far = _pair(*sides, repeat) if all(map(len, sides)) else None
        if far is not None:
            found[name] = (own, control, *far)
    return found


__all__ = ["lost_cells"]
