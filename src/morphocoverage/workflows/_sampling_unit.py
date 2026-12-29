"""The sampling unit of tables without a FOV table (private; owner, 2026-12-23).

Every analysis needs a sampling unit. It is the field of view by default (``position_id``,
``image_file``, ``fov_id``), or the column ``Setup(fov_col=...)`` names, such as a well or an
animal. When the tables have neither, each row is its own sampling unit: a western blot has no
field, and one value per lane. A row stands in for a field where the conditions are compared, and
only there: "Did I image enough?" and the Foundation say that no field was recorded
(``with_unit_note``).

``with_sampling_unit`` completes the tables given without a FOV table; tables with one are
returned as they are. The rows are named as the design scan names them (``ADDED_FOV_COLUMN``,
``row 1``, ``row 2``, ...), so a table completed by the scan or by the entry is recognised.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import pandas as pd

from .._single_values import averaged_readings, readings_said
from .._style import Status, wrap
from .._wording import NO_FIELD_KEY, listing
from ..metadata import (
    CANONICAL_ID_COLUMNS,
    MORPHOBRICKS_FOV_CANDIDATES,
    TARGET_COLUMN,
    column_has_values,
)
from ..retrospective.report import NO_FIELD, REPORT_TITLE
from ..schema import MissingFovTableWarning, fov_table_from_observations
from ._scan_fields import ADDED_FOV_COLUMN, fov_column, row_names, rows_are_units
from ._scan_parts import groups_with_values
from ._unit_names import UNIT_NAMES, row_names_for, unit_names

if TYPE_CHECKING:
    from ..retrospective import MicroscopistReport
    from .setup import Setup

UNIT_KEY = "sampling_unit"  # the setting that says it
ROWS = "Sampling unit: each row, as no column names a field of view and none was chosen."
# What was measured on the fields themselves, and what the report says in its place.
FIELD_RESULTS = ("variability", "object_rules", "sufficiency")
NO_FIELD_TEXT = (
    "Not assessed: no field recorded. Each row counts as one field for comparing the conditions "
    "only."
)


# Names that are likely a field's, though not read as one ("FOV", "image name", ...).
_FIELD_WORDS = ("fov", "field", "position", "image", "site")
FIELD_LIKE = frozenset(w + end for w in _FIELD_WORDS for end in ("", "id", "name", "file")) | {
    "fieldofview",
    "filename",
}


class SampledTables(NamedTuple):
    """The tables with a FOV table, whether it was ``rebuilt`` from fields the observations
    name (those without observations are unknown), and what the report says of the unit
    (``said``; ``None`` for tables whose fields are fields of view)."""

    objects: pd.DataFrame
    fovs: Any
    rebuilt: bool
    said: str | None
    names: tuple[str, str] | None = None  # the unit's words, where the report can use them

    def now(self, objects: pd.DataFrame, fovs: pd.DataFrame) -> SampledTables:
        """The same reading of the tables as a later step completed them."""
        return self._replace(objects=objects, fovs=fovs)

    @property
    def settings(self) -> dict[str, Any]:
        """What the report's settings record: ``UNIT_KEY`` and ``UNIT_NAMES``, or nothing."""
        if self.said is None:
            return {}
        return {UNIT_KEY: self.said} | ({UNIT_NAMES: self.names} if self.names else {})


def each_row(objects: pd.DataFrame) -> pd.DataFrame:
    """``objects`` with each row named as its own sampling unit (kept when they are)."""
    if rows_are_units(objects):
        return objects
    return objects.assign(**{ADDED_FOV_COLUMN: row_names(len(objects))})


def no_field(said: str | None) -> bool:
    """Whether what the report says of the unit is that each row is one: no field recorded."""
    return said is not None and said.startswith(ROWS)


def _rows_said(objects: pd.DataFrame, setup: Setup, readings: str | None) -> str:
    """``ROWS`` and the ``readings`` averaged (``readings_said``), naming the columns that look
    like a field's, not read as one."""
    declared = {*setup.columns, *(setup.group_cols or ())}
    names = [c for c in objects.columns if c != ADDED_FOV_COLUMN and c not in declared]
    like = [c for c in names if re.sub("[^a-z]", "", str(c).lower()) in FIELD_LIKE]
    empty = [
        c for c in MORPHOBRICKS_FOV_CANDIDATES if c in objects and not column_has_values(objects, c)
    ]
    found = f" {readings}" if readings else ""
    if like:
        named = listing([repr(c) for c in like], 3)
        found += (
            f" The table has {named}: if it names the field, choose it as the sampling unit "
            f"(in Python, Setup(fov_col={like[0]!r}))."
        )
    if empty:
        found += f" The table's {listing([repr(c) for c in empty], 3)} is empty."
    if row_names_for(objects, setup) is None:  # the report keeps its own words
        found = f" Where this report says field, read row.{found}"
    return ROWS + found


def refuse_rows(objects: Any, fovs: Any, workflow: str) -> tuple[Any, Any]:
    """The tables, refused to plan in fields (``optimise``, ``benchmark``) when no field was
    recorded, as with the tables the design scan completes."""
    tables = isinstance(objects, pd.DataFrame) and isinstance(fovs, pd.DataFrame)
    if tables and rows_are_units(objects, fovs):
        raise ValueError(
            f"{workflow} plans the number of fields: {NO_FIELD} (each row is its own sampling "
            "unit). Give the tables a column that names the field, such as 'position_id', or "
            "name yours with Setup(fov_col=...)"
        )
    return objects, fovs


def without_field_results(results: dict[str, Any], said: str | None) -> None:
    """Leave out of ``results`` (in place) what was measured on rows read as fields, when no
    field was recorded (``no_field``); the discovery then says what the rows of a repeat share
    in the words of such a table (``NO_FIELD_KEY``)."""
    if not no_field(said):
        return
    for key in FIELD_RESULTS:
        results.pop(key, None)
    if results.get("discovery") is not None:
        results["discovery"] = rows_screened(results["discovery"])
    if results.get("contrast") is not None:  # its text then points to no answer on fields
        results["contrast"] = rows_screened(results["contrast"])


def rows_screened(result: Any) -> Any:
    """``result`` (the discovery, the contrast) of rows that each are their own sampling unit,
    recorded as such."""
    return replace(result, settings={**result.settings, NO_FIELD_KEY: True})


def with_unit_note(
    document: MicroscopistReport, said: str | None, single: bool = False
) -> MicroscopistReport:
    """``document`` with what its sampling unit is, first among the notes every answer is read
    with; unchanged when its fields are fields of view (``said`` is ``None``). When each row is
    the unit, no field was recorded: it stands in for one where the conditions are compared, and
    "Did I image enough?" is not assessed (owner, 2026-12-23), and why fields are counted is
    not asked. With one value for each condition and repeat (``single``) nothing limits the
    sampling within a repeat, so that is not asked either (owner, 29 December 2026)."""
    if said is None:
        return document
    document = replace(document, notes=(said, *document.notes))
    if not no_field(said):
        return document
    text = wrap(NO_FIELD_TEXT, 2, hang=2)
    said_of = {
        "sections": text,
        "short": text,
        "headlines": NO_FIELD,
        "statuses": Status.NOT_ASSESSED,
        "inputs": "not assessed",
    }
    left = {"unit", "profile"} if single else {"unit"}
    parts: dict[str, Any] = {
        name: {k: v for k, v in getattr(document, name).items() if k not in left}
        | {"enough": value}
        for name, value in said_of.items()
    }
    return replace(document, title=document.title.replace(REPORT_TITLE, "Report", 1), **parts)


def with_sampling_unit(
    objects: Any, fovs: Any, setup: Setup, rebuilt: bool = False
) -> SampledTables:
    """The tables with a sampling unit (see the module). ``rebuilt``: the caller says ``fovs``
    was rebuilt from the observations."""
    if not isinstance(objects, pd.DataFrame):  # refused by the workflow's own check
        return SampledTables(objects, fovs, rebuilt, None)
    if fovs is not None:
        if isinstance(fovs, pd.DataFrame) and rows_are_units(objects, fovs):
            readings = readings_said(objects, setup.observation_unit)
            return SampledTables(
                objects,
                fovs,
                False,
                _rows_said(objects, setup, readings),
                row_names_for(objects, setup),
            )
        if rebuilt and setup.fov_col is not None:  # as the design scan completes the tables
            return SampledTables(objects, fovs, rebuilt, *_unit_said(setup.fov_col, objects))
        return SampledTables(objects, fovs, rebuilt, None)
    column = fov_column(objects, setup.fov_col)
    if column is not None and column not in objects.columns:
        raise ValueError(f"the sampling unit fov_col={column!r} is not a column of the table")
    rows = column is None or rows_are_units(objects)
    if rows:
        column, given = ADDED_FOV_COLUMN, objects
        objects = averaged_readings(each_row(given), setup.observation_unit, setup.group_cols)
        said = _rows_said(given, setup, readings_said(objects, setup.observation_unit))
    fovs = _units_table(objects, column, setup)
    if rows:
        return SampledTables(objects, fovs, False, said, row_names_for(objects, setup))
    return SampledTables(objects, fovs, True, *_unit_said(column, objects))


def _unit_said(column: str, objects: pd.DataFrame) -> tuple[str | None, Any]:
    """What the report says of the unit ``column``, and its words; neither for a field of
    view."""
    if column in MORPHOBRICKS_FOV_CANDIDATES:
        return None, None
    names, said = unit_names(column, objects), f"Sampling unit: {column!r}"
    if names is None:
        return f"{said}. Where this report says field, read {column}.", None
    return f"{said}, in place of the field of view.", names


def _units_table(objects: pd.DataFrame, column: str, setup: Setup) -> pd.DataFrame:
    """One row per sampling unit: its groups, its name, and the columns the Setup declares."""
    groups = groups_with_values(objects, None)
    key = list(dict.fromkeys([*groups, *(setup.group_cols or ()), column]))
    named = [*CANONICAL_ID_COLUMNS, TARGET_COLUMN, *_declared(setup)]
    carry = [c for c in dict.fromkeys(named) if c not in key and column_has_values(objects, c)]
    with warnings.catch_warnings():
        # fallback: the report says it, among the notes every answer is read with
        warnings.simplefilter("ignore", MissingFovTableWarning)
        return fov_table_from_observations(objects, key, carry=carry)


def _declared(setup: Setup) -> list[str]:
    """The columns of the unit's table a Setup names: the control's, the order, the stage."""
    selectors = (setup.control, getattr(setup.positive, "selector", None))
    named = [c for s in selectors if isinstance(s, Mapping) for c in s]
    order = [setup.acquisition_order_col] if setup.acquisition_order_col is not None else []
    return [*named, *order, *(setup.stage_cols or ())]
