"""How the design scan identifies the fields (private; split out of ``workflows.scan``): the field
identifier, added when the observations name none, the group columns of either table with the
declared ones, the field key, and the FOV table, given or built from the observations (#363).

Shared-private: used by ``workflows.scan`` (``scan_declared``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import pandas as pd

from ..metadata import (
    CONDITION_COLUMN,
    MORPHOBRICKS_FOV_CANDIDATES,
    REPEAT_COLUMN,
    TECHNICAL_REPEAT_COLUMN,
    column_has_values,
)
from ..sampling_unit.contrast_sampling import MIN_FIELDS
from ._scan_parts import groups_with_values, with_fov_groups

# The image identifier the scan adds when the tables have none: one image per row.
ADDED_FOV_COLUMN = "position_id"
_ROW_NAME = re.compile("row [1-9][0-9]*")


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


def fov_column(objects: pd.DataFrame, fov_col: str | None) -> str | None:
    """The field identifier: ``fov_col``, else the first MorphoBricks candidate with values in
    the observations (the column that links them to the FOV table)."""
    if fov_col is not None:
        return fov_col
    for name in MORPHOBRICKS_FOV_CANDIDATES:
        if column_has_values(objects, name):
            return name
    return None


def few_fields_line(
    objects: pd.DataFrame, fov_col: str | None, control: Mapping[str, Any] | None
) -> tuple[str, ...]:
    """What a check says before the run when "Did I sample enough?" cannot judge some comparison:
    a condition of one biological repeat holds observations in fewer than ``MIN_FIELDS`` fields.
    Empty with enough fields, without a control, a condition or a recorded field."""
    column = fov_column(objects, fov_col)
    within = [REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN]
    key = [c for c in (CONDITION_COLUMN, *within, column) if c in objects.columns]
    if control is None or CONDITION_COLUMN not in key or column not in key:
        return ()
    if rows_are_units(objects):
        return ()
    side = [c for c in key if c in (CONDITION_COLUMN, REPEAT_COLUMN)]
    fewest = objects[key].drop_duplicates().groupby(side, sort=False, dropna=False).size().min()
    if fewest >= MIN_FIELDS:
        return ()
    line = (
        f'"Did I sample enough?" needs at least {MIN_FIELDS} fields a side, the condition and its '
        f"control, in each biological repeat; the fewest here is {fewest}."
    )
    return (line,)


class Fields(NamedTuple):
    """How the scan identifies the fields: the identifier ``column`` (``added`` when the
    observations name none), the group columns, the field ``key`` (groups, then the
    identifier; empty when a declared identifier is missing: each row then counts as one
    field), the FOV table (``given``, or built from the objects), the ``observations``
    the design reads (with the FOV table's group columns attached when it holds them) and the
    group columns the checks are told (``checked``: None, theirs, unless some were declared)."""

    column: str
    added: bool
    groups: list[str]
    key: list[str]
    fovs: pd.DataFrame | None
    given: bool
    observations: pd.DataFrame
    checked: list[str] | None = None


def fields(
    objects: pd.DataFrame,
    fovs: pd.DataFrame | None,
    fov_col: str | None,
    declared: Sequence[str] | None = None,
) -> Fields:
    """The fields of the tables (#363). Without an identifier in the observations each row is
    its own image (``ADDED_FOV_COLUMN``, added to ``objects`` in place); a FOV table given is
    kept even then, never read as "no FOV table": that it cannot be linked is the data
    check's finding. A declared ``fov_col`` the observations lack stays the identifier the data
    check names, and the design counts rows. The groups are those of either table, then the
    ``declared`` ones (each named to the checks, even one the observations lack)."""
    given = fovs is not None
    declared = list(declared or ())
    if fov_col is not None and fov_col not in objects.columns:
        return Fields(fov_col, True, [], [], fovs, given, objects, declared or None)
    found_fov = fov_column(objects, fov_col)
    added_fov = found_fov is None or (not given and rows_are_units(objects))
    if found_fov is None:
        found_fov = ADDED_FOV_COLUMN
        objects[found_fov] = row_names(len(objects))
    named = list(dict.fromkeys([*groups_with_values(objects, fovs), *declared]))
    observations = objects if added_fov else with_fov_groups(objects, fovs, found_fov, named)
    groups = [c for c in named if c in observations.columns]
    fov_key = [*groups, found_fov]
    if not given:
        fovs = objects[fov_key].drop_duplicates().reset_index(drop=True)
    checked = named if declared else None
    return Fields(found_fov, added_fov, groups, fov_key, fovs, given, observations, checked)
