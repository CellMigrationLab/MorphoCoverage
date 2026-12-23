"""One row per image: how many cells it holds, how dense they are, and what they measure on average
(#602; owner, 2026-10-28).

``summarise_fields`` turns a table of cells into a table of images, a **separate** table whose
observation unit is the field (``fov``): it is never attached to the table of cells. A row is one
acquired field or, when the cells carry plane coordinates (``z``, ``t``, ...), one plane of it.

- **Count and density.** Every cell of the table counts, and so do those cut by the border and left
  out of it before (``border_col``, a count per image). Density is cells per unit of the **analysed
  area** (``area_col``: the image's, or the part of it that was analysed). An acquired image without
  cells counts 0, at density 0.
- **Features**, by the kind declared for each (``kinds``): ``"linear"`` gives the mean, the median
  and the SD; ``("angle", 180)`` the circular mean and the circular spread (0: all alike, 1: no
  common direction) of a feature that repeats every 180 of its units (an axis in degrees; 360 for a
  direction); ``"position"`` and ``"embedding"`` are named and never summarised, since an average
  position or an average coordinate means nothing.
- **Defined values only.** A missing value is left out, never filled, and ``<feature>_n`` says how
  many cells each number rests on. The cells of the table are taken to be complete ones.

A number that does not exist is missing, with its reason in ``reasons``: ``no_objects``,
``no_defined_value``, ``too_few_objects`` (an SD of fewer than 2), ``no_direction`` (angles that
cancel out) or ``no_area``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._acquisition import ACQUISITION, acquisition_identity
from ._binary_scale import mean_and_var
from ._checks import is_positive_finite
from ._frozen import owned
from ._identity import row_keys
from ._repeat_alias import refuse_repeat_alias
from ._wording import count, listing
from .metadata import WITHIN_FOV_METADATA_COLUMNS
from .schema import validate_input_tables

KINDS = ("linear", "angle", "position", "embedding")
STATISTICS = {"linear": ("mean", "median", "sd"), "angle": ("circular_mean", "circular_spread")}
COUNT, DENSITY = "n_objects", "density"
NO_OBJECTS, NO_VALUE, TOO_FEW = "no_objects", "no_defined_value", "too_few_objects"
NO_DIRECTION, NO_AREA = "no_direction", "no_area"
# Below this length of the mean direction, rounding alone decides where it points.
_CANCELLED = 1e-9


@owned("table", "reasons", "settings")
@dataclass(frozen=True)
class FieldSummary:
    """``table``: one row per image, its key and its numbers (``observation_unit`` ``fov``);
    ``reasons``: one row per missing number, with the image's key, the ``statistic`` (the
    column) and the ``reason``; ``settings``: how it was made."""

    table: pd.DataFrame
    reasons: pd.DataFrame
    settings: dict[str, Any]
    observation_unit: str = "fov"


def _linear(values: np.ndarray, _: float) -> dict[str, float | str]:
    """The mean, median and SD of defined values."""
    if not len(values):
        return dict.fromkeys(STATISTICS["linear"], NO_VALUE)
    sd = float(np.sqrt(mean_and_var(values)[1])) if len(values) > 1 else TOO_FEW
    return {"mean": float(values.mean()), "median": float(np.median(values)), "sd": sd}


def _angle(values: np.ndarray, period: float) -> dict[str, float | str]:
    """The circular mean, from 0 up to ``period``, and 1 minus the mean direction's length."""
    if not len(values):
        return dict.fromkeys(STATISTICS["angle"], NO_VALUE)
    direction = np.exp(2j * np.pi * values / period).mean()
    length = float(np.abs(direction))
    if length < _CANCELLED:
        return {"circular_mean": NO_DIRECTION, "circular_spread": 1.0}
    mean = float(np.angle(direction) / (2 * np.pi) * period % period)
    return {"circular_mean": mean, "circular_spread": max(0.0, 1.0 - length)}


_SUMMARY = {"linear": _linear, "angle": _angle}


def _checked_kinds(kinds: Mapping[str, Any]) -> dict[str, tuple[str, float]]:
    """Each feature's kind and period (1 for a feature without one)."""
    if not isinstance(kinds, Mapping) or not kinds:
        raise TypeError(f"kinds must map each feature to its kind, one of {list(KINDS)}")
    found, problems = {}, []
    for feature, given in kinds.items():
        kind, period = given if isinstance(given, tuple) and len(given) == 2 else (given, None)
        if kind == "angle" and is_positive_finite(period):
            found[feature] = (kind, float(period))
        elif kind in KINDS and kind != "angle" and period is None:
            found[feature] = (kind, 1.0)
        else:
            problems.append(f"{feature!r} is {given!r}")
    if problems:
        raise ValueError(
            f"{listing(problems, 4)}: a kind is 'linear', 'position', 'embedding' or "
            "('angle', the range after which it repeats), such as ('angle', 180) for the "
            "orientation of an axis in degrees and ('angle', 360) for a direction"
        )
    return found


def _axes(objects: pd.DataFrame) -> list[str]:
    """The plane coordinates that the cells carry."""
    return [c for c in WITHIN_FOV_METADATA_COLUMNS if c in objects.columns]


def _images(
    objects: pd.DataFrame, fovs: pd.DataFrame, key: Sequence[str], planes: pd.DataFrame | None
) -> tuple[pd.DataFrame, list[str]]:
    """The acquired images, one row each, and the columns that name one."""
    if planes is None:
        return fovs.reset_index(drop=True), list(key)
    axes = _axes(objects)
    named = [*key, *axes]
    lacking = [c for c in named if c not in planes.columns]
    if lacking or not axes:
        what = listing(lacking, 6) if lacking else "z, c or t in the table of cells"
        raise ValueError(f"planes cannot be matched to the cells: no column {what}")
    if planes[named].isna().any(axis=None) or len(set(row_keys(planes, named))) < len(planes):
        raise ValueError(f"planes must name each plane once, by {named}, with no empty cell")
    fields = set(row_keys(fovs, list(key)))
    if set(row_keys(planes, list(key))) != fields:
        raise ValueError("planes and fovs must hold the same fields")
    return planes.reset_index(drop=True), named


def _areas(images: pd.DataFrame, area_col: str | None) -> np.ndarray:
    """Each image's analysed area, missing where it is not given."""
    if area_col is None:
        return np.full(len(images), np.nan)
    values = _numbers(images, area_col)
    if (values <= 0).any() or np.isinf(values).any():
        raise ValueError(f"{area_col!r} must hold positive areas (an empty cell: not known)")
    return values


def _numbers(images: pd.DataFrame, column: str) -> np.ndarray:
    if column not in images.columns:
        raise ValueError(f"the table of images has no column {column!r}")
    if not pd.api.types.is_numeric_dtype(images[column]):
        raise ValueError(f"{column!r} must hold numbers")
    return images[column].to_numpy(dtype=float, na_value=np.nan)


def _border(images: pd.DataFrame, border_col: str | None) -> np.ndarray:
    """The cells each image lost to its border: whole numbers, given for every image."""
    if border_col is None:
        return np.zeros(len(images), dtype=int)
    values = _numbers(images, border_col)
    if not (np.isfinite(values) & (values >= 0) & (values % 1 == 0)).all():
        raise ValueError(f"{border_col!r} must hold a count for every image, 0 for none")
    return values.astype(int)


def summarise_fields(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    kinds: Mapping[str, str | tuple[str, float]],
    planes: pd.DataFrame | None = None,
    area_col: str | None = None,
    border_col: str | None = None,
    fov_col: str | None = None,
) -> FieldSummary:
    """The summary of every acquired image (see the module). ``fovs`` lists every acquired field,
    those without cells too, and ``planes`` every acquired plane when the cells lie in several.
    ``area_col`` and ``border_col`` are columns of ``planes`` when it is given, else of ``fovs``."""
    refuse_repeat_alias(objects=objects, fovs=fovs)
    checked = _checked_kinds(kinds)
    absent = [feature for feature in checked if feature not in objects.columns]
    if absent:
        raise ValueError(f"the table of cells has no column {listing(absent, 6)}")
    axes = _axes(objects)
    if planes is None and axes and len(objects[axes].drop_duplicates()) > 1:
        raise ValueError(
            f"the cells lie in several planes ({listing(axes, 5)}): pass planes, a table with one "
            "row per plane acquired, so that a plane without cells is counted as well"
        )
    # A cell of several planes is one row in each here: the image is the unit, not the cell.
    unit = "object" if planes is None else "slice"
    data = validate_input_tables(
        objects, fovs=fovs, feature_cols=list(checked), fov_col=fov_col, observation_unit=unit
    )
    images, named = _images(data.objects, data.fovs, data.fov_key, planes)
    found = _image_of_each(data.objects, images, named)
    columns: dict[str, list[Any]] = {}
    own = np.bincount(found, minlength=len(images))
    columns[COUNT] = [int(n) for n in own + _border(images, border_col)]
    areas = _areas(images, area_col)
    columns[DENSITY] = [
        n / area if np.isfinite(area) else NO_AREA
        for n, area in zip(columns[COUNT], areas, strict=True)
    ]
    ends = np.cumsum(own)[:-1]
    order = np.argsort(found, kind="stable")
    for feature, (kind, period) in checked.items():
        if kind in _SUMMARY:
            values = data.objects[feature].to_numpy(dtype=float, na_value=np.nan)
            columns |= _feature_columns(feature, np.split(values[order], ends), kind, period)
    settings = {
        "kinds": dict(kinds),
        "not_summarised": [f for f, (kind, _) in checked.items() if kind not in _SUMMARY],
        "area_col": area_col,
        "border_col": border_col,
        "key": named,
        ACQUISITION: acquisition_identity(data),
    }
    return FieldSummary(*_tables(images[named], columns), settings)


def _image_of_each(objects: pd.DataFrame, images: pd.DataFrame, named: list[str]) -> np.ndarray:
    """The position of each cell's image."""
    at = {key: i for i, key in enumerate(row_keys(images, named))}
    found = np.array([at.get(key, -1) for key in row_keys(objects, named)], dtype=int)
    if (found < 0).any():
        lost = count(int((found < 0).sum()), "cell")
        raise ValueError(f"{lost} of the table lie in a plane that planes does not name")
    return found


def _tables(
    images: pd.DataFrame, columns: Mapping[str, list[Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The numbers beside each image's key, and the reason of each number that is missing."""
    numbers = {
        name: [np.nan if isinstance(value, str) else value for value in given]
        for name, given in columns.items()
    }
    table = pd.concat([images, pd.DataFrame(numbers, index=images.index)], axis=1)
    missing = [
        (i, name, value)
        for name, given in columns.items()
        for i, value in enumerate(given)
        if isinstance(value, str)
    ]
    why = images.iloc[[i for i, _, _ in missing]].reset_index(drop=True)
    why["statistic"] = pd.Series([name for _, name, _ in missing], dtype=object)
    why["reason"] = pd.Series([reason for _, _, reason in missing], dtype=object)
    return table, why


def _feature_columns(
    feature: str, parts: Sequence[np.ndarray], kind: str, period: float
) -> dict[str, list[Any]]:
    """One feature's columns, an image without cells saying so in each."""
    defined = [part[~np.isnan(part)] for part in parts]
    found = [
        _SUMMARY[kind](values, period) if len(part) else dict.fromkeys(STATISTICS[kind], NO_OBJECTS)
        for part, values in zip(parts, defined, strict=True)
    ]
    columns = {f"{feature}_{name}": [row[name] for row in found] for name in STATISTICS[kind]}
    return {**columns, f"{feature}_n": [len(values) for values in defined]}


__all__ = ["KINDS", "FieldSummary", "summarise_fields"]
