"""The outlined cells per field of a condition and its control, when far apart (private; owner,
25 December 2026).

Cells that got no outline are missing from every table, and the cells that are left can differ
from the control's for that reason alone. Two drugs of a public Cell Painting set leave about 13
cells per field against 144, and nothing beside "Do the conditions differ?" said so. It is a
description, not a test: no p, no interval, and the answer's marker does not change.

**When it is said** (``lost_cells``): the average number of cells per field, over the fields of
the biological repeats that hold both, is at least ``FAR`` times lower or higher than the
control's, and it is so on the same side in every one of these repeats. Fields acquired without
a cell count. Only for individual outlined objects (``OBJECT_LIKE_UNITS``), several to a field:
the number of patches, slices or tracks per field is no such sign, and a table with one cell or
fewer per field on both sides gives no number per field.

It is part of the answer (``_report_steps``), which the page gives in "In short".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._observation_units import OBJECT_LIKE_UNITS
from ..schema import observation_words

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport

FAR = 2.0
SHOWN = 3
FEWER = "Missing outlines can cause this: check them first."
MORE = "Cells cut into pieces can cause this: check the outlines first."
BOTH = "Missing outlines, or cells cut into pieces, can cause this: check the outlines first."


def _side(rows: pd.DataFrame) -> float:
    return float(rows["objects"].sum() / rows["fields"].sum())


def _pair(mine: pd.DataFrame, control: pd.DataFrame, repeat: str | None) -> tuple | None:
    """``(cells per field, the control's, the shared repeats)`` when far apart, else None."""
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
    return cells, others, len(shared)


def _about(value: float) -> str:
    return f"{value:.0f}" if value >= 9.95 or value == 0 else f"{value:.1f}"


def _advice(found: list[tuple]) -> str:
    """What to check first: fewer cells than the control, more, or both among the conditions."""
    lower = [cells < others for _, _, cells, others, _ in found]
    return FEWER if all(lower) else BOTH if any(lower) else MORE


def lost_cells(results: Mapping[str, Any]) -> str | None:
    """The sentence on the conditions whose cells per field are far from their own control's
    (the farthest first, ``SHOWN`` named), or None (see the module)."""
    overview, contrast = results.get("overview"), results.get("contrast")
    if overview is None or contrast is None or not len(contrast.table):
        return None
    if overview.settings.get("observation_unit") not in OBJECT_LIKE_UNITS:
        return None
    layout, named = overview.layout, overview.settings
    condition, repeat = named["condition_col"], named["repeat_col"]
    if condition is None:
        return None
    found = []
    pairs = contrast.table[["condition", "control_condition"]].drop_duplicates()
    for name, control in pairs.itertuples(index=False):
        sides = [layout[layout[condition] == side] for side in (name, control)]
        far = _pair(*sides, repeat) if all(map(len, sides)) else None
        if far is not None:
            found.append((name, control, *far))
    if not found:
        return None
    found.sort(key=lambda row: min(row[2], row[3]) / max(row[2], row[3]))
    parts = []
    for name, control, cells, others, repeats in found[:SHOWN]:
        side, amount = ("lower", "fewer") if cells < others else ("higher", "more")
        low, high = sorted((cells, others))
        part = f"about {_about(cells)} in {name} and {_about(others)} in {control}"
        part += f", {_about(high / low)} times {amount}" if low else ""
        part += f", {side} in {repeats} of {repeats} repeats" if repeats else ""
        parts.append(part)
    more = f"; and {len(found) - SHOWN} more" if len(found) > SHOWN else ""
    words = observation_words(named)[1]
    return f"Outlined {words} per field: {'; '.join(parts)}{more}. {_advice(found)}"


def with_lost_cells(document: MicroscopistReport, results: Mapping[str, Any]) -> MicroscopistReport:
    """The report with ``lost_cells`` after the one-line answer of “Do the conditions differ?”;
    its marker and
    its section stay as they are."""
    said = lost_cells(results)
    if said is None:
        return document
    answer = document.headlines.get("conditions", "").rstrip(".")
    joined = ". ".join(part for part in (answer, said.rstrip(".")) if part)
    return replace(document, headlines={**document.headlines, "conditions": joined})


__all__ = ["lost_cells", "with_lost_cells"]
