"""Rows that are each their own sampling unit, and the one rule for a table of single values: one
per condition and repeat, as a western blot gives (private).

What is said of the fields, the wells, the cells and the number of values of a repeat then does
not apply and is left out. A table of cells cut by mistake to one a repeat looks the same, so the
declared unit decides: only a unit of ``SINGLE_UNITS``, never an object of an image, an undeclared
unit or a table that names an image. Every other table keeps every note.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from ._observation_units import normalize_observation_unit
from .metadata import (
    CONDITION_COLUMN,
    MORPHOBRICKS_FOV_CANDIDATES,
    REPEAT_COLUMN,
    column_has_values,
)

# The image identifier added when the tables have none: one image per row.
ADDED_FOV_COLUMN = "position_id"
_ROW_NAME = re.compile("row [1-9][0-9]*")

# The setting of a result that says its table holds single values (``single_values``).
SINGLE_VALUES = "single_values"
# The units, and their plurals, whose rows can be one value per condition and repeat.
SINGLE_UNITS = frozenset(
    ("blot", "western_blot", "band", "lane", "gel", "lysate", "sample")
    + ("animal", "mouse", "mice", "donor", "patient")
)
_IMAGE_COLUMNS = (*MORPHOBRICKS_FOV_CANDIDATES, "mask_file", "patch_file", "label_id", "patch_id")


def row_names(rows: int) -> list[str]:
    """The names given to ``rows`` rows when no field was recorded."""
    return [f"row {i + 1}" for i in range(rows)]


def rows_are_units(objects: pd.DataFrame, fovs: pd.DataFrame | None = None) -> bool:
    """Whether the tables record no field: ``objects`` names each row as its own sampling unit
    (``row_names``), some of them left out or in another order too, and ``fovs``, when given,
    lists only such rows."""
    tables = [objects] if fovs is None else [objects, fovs]
    return bool(len(objects)) and all(_each_a_row(table) for table in tables)


def _each_a_row(table: pd.DataFrame) -> bool:
    """Whether every row of ``table`` has a row's name of its own."""
    if ADDED_FOV_COLUMN not in table.columns:
        return False
    names = table[ADDED_FOV_COLUMN]
    named = all(isinstance(n, str) and _ROW_NAME.fullmatch(n) for n in names)
    return named and names.is_unique


def single_values(objects: pd.DataFrame, unit: Any, fovs: pd.DataFrame | None = None) -> bool:
    """Whether the tables hold single values (see the module): the declared ``unit`` is one of
    ``SINGLE_UNITS``, no image is named, and each condition and repeat holds one row at most."""
    if not isinstance(unit, str) or not unit.strip():
        return False
    label = normalize_observation_unit(unit)
    if label not in SINGLE_UNITS and label.removesuffix("s") not in SINGLE_UNITS:
        return False
    images = [c for c in _IMAGE_COLUMNS if c != ADDED_FOV_COLUMN]
    if any(c in objects and column_has_values(objects, c) for c in images):
        return False
    keys = [CONDITION_COLUMN, REPEAT_COLUMN]
    if not rows_are_units(objects, fovs) or not set(keys) <= set(objects.columns):
        return False
    return not objects.duplicated(keys).any()
