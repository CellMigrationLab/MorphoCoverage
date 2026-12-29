"""Rows that are each their own sampling unit, and the one rule for a table of single values: one
per condition and repeat, as a western blot gives (private).

What is said of the fields, the wells, the cells and the number of values of a repeat then does
not apply and is left out. A table of cells cut by mistake to one a repeat looks the same, so the
declared unit decides: only a unit of ``SINGLE_UNITS``, never an object of an image, an undeclared
unit or a table that names an image. Every other table keeps every note.

By the same rule, several readings of one sample (``technical_repeat``, each holding one value) are
averaged first (``averaged_readings``; owner, 2026-12-25): never cells.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ._observation_units import normalize_observation_unit, unit_words
from .metadata import (
    CONDITION_COLUMN,
    CONDITION_ID_COLUMN,
    MORPHOBRICKS_FOV_CANDIDATES,
    REPEAT_COLUMN,
    REPEAT_GROUP_COLUMN,
    TARGET_COLUMN,
    TECHNICAL_REPEAT_COLUMN,
    TECHNICAL_REPEAT_ID_COLUMN,
    column_has_values,
    empty_values,
)

# The image identifier added when the tables have none: one image per row.
ADDED_FOV_COLUMN = "position_id"
_ROW_NAME = re.compile("row [1-9][0-9]*")

# The setting of a result that says its table holds single values (``single_values``).
SINGLE_VALUES = "single_values"
# The setting of an overview that says its rows are samples of no image (``samples``).
SAMPLES = "samples"
# The column of a table whose readings were averaged: how many each row is the mean of.
READINGS_COLUMN = "readings_averaged"
# The optional column that names the gel of a blot (``_gels``), and what joins the gels of the
# readings averaged into one row.
GEL_COLUMN = "gel"
TOGETHER = " + "
# The columns that name what a lane shows, read to warn of two proteins in one column of values.
PROTEIN_COLUMNS = ("protein", "antibody", TARGET_COLUMN)
# The true/false column of the bands marked as saturated.
SATURATED_COLUMN = "saturated"
_TRUE, _FALSE = {"true", "yes", "1", "1.0"}, {"false", "no", "0", "0.0"}
_JOINED = {GEL_COLUMN, SATURATED_COLUMN, *PROTEIN_COLUMNS}
_SAMPLE = [CONDITION_COLUMN, REPEAT_COLUMN]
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


def _single_unit(objects: pd.DataFrame, unit: Any, named_by: Sequence[str] = _SAMPLE) -> bool:
    """Whether the declared ``unit`` is one of ``SINGLE_UNITS`` and ``objects`` names no image,
    but has the columns ``named_by``."""
    if not isinstance(unit, str) or not unit.strip():
        return False
    label = normalize_observation_unit(unit)
    if label not in SINGLE_UNITS and label.removesuffix("s") not in SINGLE_UNITS:
        return False
    named = [c for c in _IMAGE_COLUMNS if column_has_values(objects, c)]
    if named and not (named == [ADDED_FOV_COLUMN] and rows_are_units(objects)):
        return False
    return set(named_by) <= set(objects.columns)


def reads_gels(objects: pd.DataFrame, unit: Any) -> bool:
    """Whether the column ``gel`` is read: a table of ``SINGLE_UNITS`` that names no image and
    has a gel in some row (its repeats may have another name: different donors)."""
    given = column_has_values(objects, GEL_COLUMN)
    return given and _single_unit(objects, unit, [CONDITION_COLUMN])


def samples(objects: pd.DataFrame, unit: Any, fovs: pd.DataFrame | None = None) -> bool:
    """Whether each row is a sample that no microscope imaged, however many a condition and repeat
    hold: the declared ``unit`` is one of ``SINGLE_UNITS`` and no image is named."""
    return _single_unit(objects, unit) and rows_are_units(objects, fovs)


def of_samples(results: Mapping[str, Any]) -> bool:
    """Whether the ``results`` of a report are of ``samples``, as its overview says."""
    seen = results.get("overview")
    return seen is not None and bool(seen.settings.get(SAMPLES))


def single_values(objects: pd.DataFrame, unit: Any, fovs: pd.DataFrame | None = None) -> bool:
    """Whether the tables hold single values (see the module): the declared ``unit`` is one of
    ``SINGLE_UNITS``, no image is named, and each condition and repeat holds one row at most."""
    return samples(objects, unit, fovs) and not objects.duplicated(_SAMPLE).any()


def several_rows(objects: pd.DataFrame, unit: Any) -> int:
    """For how many samples (a condition in a biological repeat) a table of ``SINGLE_UNITS`` that
    names no image holds several rows: readings that ``averaged_readings`` could not average,
    since no ``technical_repeat`` of their own says so, or samples."""
    if not _single_unit(objects, unit) or not rows_are_units(objects):
        return 0
    return int((objects.groupby(_SAMPLE, observed=True).size() > 1).sum())


def names_in(cells: pd.Series) -> set[str]:
    """The names that ``cells`` hold; a mean of readings has the name of each (``TOGETHER``)."""
    return {name for cell in cells[~empty_values(cells)] for name in str(cell).split(TOGETHER)}


def mixed_proteins(objects: pd.DataFrame, unit: Any) -> tuple[str, list[str]] | None:
    """The first of ``PROTEIN_COLUMNS`` with several names for one sample of a table of
    ``SINGLE_UNITS``, and the names; ``None`` without: their values are averaged together."""
    if not several_rows(objects, unit) and READINGS_COLUMN not in objects.columns:
        return None
    for column in PROTEIN_COLUMNS:
        if column in objects.columns:
            held = objects.groupby(_SAMPLE, observed=True)[column].agg(names_in)
            if mixed := [names for names in held if len(names) > 1]:
                return column, sorted(set().union(*mixed))
    return None


def saturated(objects: pd.DataFrame, unit: Any) -> pd.Series | None:
    """The rows of a table of ``SINGLE_UNITS`` marked as saturated; ``None`` without a true/false
    column ``saturated``."""
    if not column_has_values(objects, SATURATED_COLUMN) or not _single_unit(objects, unit):
        return None
    marks = objects[SATURATED_COLUMN].map(
        lambda cell: {name.strip().casefold() for name in str(cell).split(TOGETHER)}
    )
    known = marks[~empty_values(objects[SATURATED_COLUMN])]
    if not set().union(*known) <= _TRUE | _FALSE:
        return None
    return marks.map(lambda names: bool(names & _TRUE)).astype(bool)


def averaged_readings(
    objects: pd.DataFrame, unit: Any, groups: Sequence[str] | None = None
) -> pd.DataFrame:
    """``objects`` with the readings of each sample (a condition in a biological repeat) averaged
    into one row, and how many in ``READINGS_COLUMN``; ``objects`` itself unless the ``unit`` is
    one of ``SINGLE_UNITS``, no image is named, every row has a ``technical_repeat`` that holds
    this one row, and some sample has several. Numbers that differ within a sample are averaged
    (missing ones aside), their gels, proteins and marks are joined, other columns that do are
    left out; one of ``groups`` or of the canonical IDs that does keeps the table as it is."""
    technical = TECHNICAL_REPEAT_COLUMN
    if not _single_unit(objects, unit) or technical not in objects.columns:
        return objects
    if empty_values(objects[technical]).any() or not objects.duplicated(_SAMPLE).any():
        return objects
    if objects.duplicated([*_SAMPLE, technical]).any():
        return objects
    samples = objects.groupby(_SAMPLE, sort=False, dropna=False, observed=True)
    left_out = {*_SAMPLE, technical, TECHNICAL_REPEAT_ID_COLUMN, ADDED_FOV_COLUMN}
    others = [c for c in objects.columns if c not in left_out]
    varied = {c for c in others if (samples[c].nunique(dropna=False) > 1).any()}
    if varied & {REPEAT_GROUP_COLUMN, CONDITION_ID_COLUMN, TARGET_COLUMN, *(groups or ())}:
        return objects
    numbers = varied & set(objects.select_dtypes("number").columns) - _JOINED
    found = samples[others].head(1).drop(columns=list(varied - numbers))
    first = objects.loc[found.index, _SAMPLE]
    for column in numbers:
        found[column] = samples[column].mean().to_numpy()
    for column in sorted(varied & _JOINED):
        found[column] = [TOGETHER.join(map(str, g.dropna().unique())) for _, g in samples[column]]
    found[READINGS_COLUMN] = samples.size().to_numpy()
    found = pd.concat([first, found], axis=1)
    if ADDED_FOV_COLUMN in objects.columns:
        found[ADDED_FOV_COLUMN] = row_names(len(found))
    return found.reset_index(drop=True)


def readings_said(objects: pd.DataFrame, unit: str | None) -> str | None:
    """How many readings were averaged into how many samples, or ``None`` when none were."""
    if READINGS_COLUMN not in objects.columns:
        return None
    one, many = unit_words(unit)
    return (
        f"{int(objects[READINGS_COLUMN].sum())} readings of {len(objects)} {many}: the readings "
        f"of each {one} are averaged first, so each {one} counts once."
    )
