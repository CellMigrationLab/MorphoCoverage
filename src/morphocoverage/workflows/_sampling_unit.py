"""The sampling unit of tables without a FOV table (private; owner, 2026-12-23).

Every analysis needs a sampling unit. It is the field of view by default (``position_id``,
``image_file``, ``fov_id``), or the column ``Setup(fov_col=...)`` names, such as a well or an
animal. When the tables have neither, each row is its own sampling unit: a western blot has no
field, and one value per lane. Rows that are single cells resemble each other within a field, so
the report then warns of the tests within one repeat; the test across biological repeats
compares repeat means, so it is not affected.

``with_sampling_unit`` completes the tables given without a FOV table; tables with one are
returned as they are. The rows are named as the design scan names them (``ADDED_FOV_COLUMN``,
``row 1``, ``row 2``, ...), so a table completed by the scan or by the entry is recognised.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import pandas as pd

from .._observation_units import unit_words
from ..metadata import (
    CANONICAL_ID_COLUMNS,
    MORPHOBRICKS_FOV_CANDIDATES,
    TARGET_COLUMN,
    column_has_values,
)
from ..schema import OBJECT_LIKE_UNITS, fov_table_from_observations, resolve_observation_unit
from ._scan_fields import ADDED_FOV_COLUMN, fov_column
from ._scan_parts import groups_with_values

if TYPE_CHECKING:
    from .setup import Setup

UNIT_KEY = "sampling_unit"  # the setting that says it
ROWS = (
    "Sampling unit: each row, as no column names a field of view and none was chosen. Where "
    "this report says field, read row."
)
ROWS_OF_CELLS = (
    " {Units} of one field, well or animal resemble each other, so counting each one as "
    "independent can show a difference within a repeat that is not there. The test across "
    "biological repeats compares repeat means and is not affected. If a column names the field, "
    "the well or the animal, choose it as the sampling unit."
)


class SampledTables(NamedTuple):
    """The tables with a FOV table, whether it was ``rebuilt`` from fields the observations
    name (those without observations are unknown), and what the report says of the unit
    (``said``; ``None`` for tables whose fields are fields of view)."""

    objects: pd.DataFrame
    fovs: Any
    rebuilt: bool
    said: str | None

    def now(self, objects: pd.DataFrame, fovs: pd.DataFrame) -> SampledTables:
        """The same reading of the tables as a later step completed them."""
        return self._replace(objects=objects, fovs=fovs)

    @property
    def settings(self) -> dict[str, str]:
        """What the report's settings record: ``UNIT_KEY``, or nothing."""
        return {} if self.said is None else {UNIT_KEY: self.said}


def each_row(objects: pd.DataFrame) -> pd.DataFrame:
    """``objects`` with each row named as its own sampling unit."""
    return objects.assign(**{ADDED_FOV_COLUMN: _row_names(len(objects))})


def _row_names(rows: int) -> list[str]:
    return [f"row {i + 1}" for i in range(rows)]


def rows_are_units(objects: pd.DataFrame) -> bool:
    """Whether ``objects`` names each row as its own sampling unit (``each_row``, the scan)."""
    if ADDED_FOV_COLUMN not in objects.columns or not len(objects):
        return False
    return objects[ADDED_FOV_COLUMN].tolist() == _row_names(len(objects))


def rows_text(setup_unit: str | None) -> str:
    """What is said of rows as units; with single cells (or no unit declared), the warning."""
    unit, declared = resolve_observation_unit(setup_unit)
    if declared and unit not in OBJECT_LIKE_UNITS:
        return ROWS
    words = unit_words(unit, declared)[1]
    return ROWS + ROWS_OF_CELLS.format(Units=words.capitalize())


def with_sampling_unit(
    objects: Any, fovs: Any, setup: Setup, rebuilt: bool = False
) -> SampledTables:
    """The tables with a sampling unit (see the module). ``rebuilt``: the caller says ``fovs``
    was rebuilt from the observations."""
    if not isinstance(objects, pd.DataFrame):  # refused by the workflow's own check
        return SampledTables(objects, fovs, rebuilt, None)
    if fovs is not None:
        if rebuilt and rows_are_units(objects):
            return SampledTables(objects, fovs, False, rows_text(setup.observation_unit))
        return SampledTables(objects, fovs, rebuilt, None)
    column = fov_column(objects, setup.fov_col)
    if column is not None and column not in objects.columns:
        raise ValueError(f"the sampling unit fov_col={column!r} is not a column of the table")
    rows = column is None
    if rows:
        column, objects = ADDED_FOV_COLUMN, each_row(objects)
    fovs = _units_table(objects, column, setup)
    if rows:
        return SampledTables(objects, fovs, False, rows_text(setup.observation_unit))
    said = None
    if column not in MORPHOBRICKS_FOV_CANDIDATES:
        said = f"Sampling unit: {column!r}. Where this report says field, read {column}."
    return SampledTables(objects, fovs, True, said)


def _units_table(objects: pd.DataFrame, column: str, setup: Setup) -> pd.DataFrame:
    """One row per sampling unit: its groups, its name, and the columns the Setup declares."""
    groups = groups_with_values(objects, None)
    key = list(dict.fromkeys([*groups, *(setup.group_cols or ()), column]))
    named = [*CANONICAL_ID_COLUMNS, TARGET_COLUMN, *_declared(setup)]
    carry = [c for c in dict.fromkeys(named) if c not in key and column_has_values(objects, c)]
    with warnings.catch_warnings():
        # fallback: the report says it, among the notes every answer is read with
        warnings.simplefilter("ignore", UserWarning)
        return fov_table_from_observations(objects, key, carry=carry)


def _declared(setup: Setup) -> list[str]:
    """The columns of the unit's table a Setup names: the control's, the order, the stage."""
    selectors = (setup.control, getattr(setup.positive, "selector", None))
    named = [c for s in selectors if isinstance(s, Mapping) for c in s]
    one = [setup.acquisition_order_col, setup.experiment]
    return [*named, *(c for c in one if isinstance(c, str)), *(setup.stage_cols or ())]


__all__ = [
    "ROWS",
    "UNIT_KEY",
    "SampledTables",
    "each_row",
    "rows_are_units",
    "rows_text",
    "with_sampling_unit",
]
