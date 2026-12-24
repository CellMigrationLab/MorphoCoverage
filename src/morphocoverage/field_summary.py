"""One row per image: how many cells it holds, how dense they are, and what they measure on average
(#602; owner, 2026-10-28).

``summarise_fields`` turns a table of cells into a table of images, a **separate** table whose
observation unit is the field (``fov_summary``): it is never attached to the table of cells. A row
is one acquired field or, when the cells carry plane coordinates (``z``, ``t``, ...), one plane of
it. A table holds one kind of object: one with several ``object_set`` or ``patch_set`` is refused,
since cells and nuclei counted together mean nothing.

- **Count and density.** Every cell of the table counts, and so do those cut by the border and left
  out of it before (``border_col``, a count per image; ``n_border_cut`` in the table). When they are
  not given, the count leaves them out. Density is cells per unit of the **analysed area**
  (``area_col``: the image's, or the part of it that was analysed; ``analysed_area`` in the table).
  An acquired image without cells counts 0, at density 0.
- **Features**, by the kind declared for each (``kinds``), in the words of the feature manifests:
  ``"linear"`` gives the mean, the median and the SD. ``"axial_angle"`` (an axis: 10 and 190 degrees
  are the same) and ``"directional_angle"`` give the circular mean and the circular spread (0: all
  alike, 1: no common direction); they need their unit, so they are written as in a manifest,
  ``{"summary": "axial_angle", "angle_unit": "degrees"}``. ``"position"``, ``"embedding"`` and
  ``"none"`` are named and never summarised, since an average position means nothing.
- **Defined values only.** A missing value is left out, never filled, and ``<feature>_n`` says how
  many cells each number rests on. The cells of the table are taken to be complete ones.

A number that does not exist is missing, with its reason in ``reasons``: ``no_objects``,
``no_defined_value``, ``too_few_objects`` (an SD of fewer than 2), ``no_direction`` (angles that
cancel out), ``no_area`` or ``border_not_given``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._acquisition import ACQUISITION, acquisition_identity
from ._binary_scale import mean_and_var
from ._frozen import owned
from ._identity import row_keys
from ._repeat_alias import refuse_repeat_alias
from ._wording import count, listing
from .metadata import WITHIN_FOV_METADATA_COLUMNS
from .schema import validate_input_tables

_ANGLES = {"axial_angle": 0.5, "directional_angle": 1.0}  # the turns after which it repeats
_TURN = {"degrees": 360.0, "radians": 2 * np.pi}
_KINDS = ("linear", *_ANGLES, "position", "embedding", "none")
_CIRCULAR = ("circular_mean", "circular_spread")
_STATISTICS = {"linear": ("mean", "median", "sd"), **dict.fromkeys(_ANGLES, _CIRCULAR)}
_SETS = ("object_set", "patch_set")
COUNT, DENSITY, BORDER, AREA = "n_objects", "density", "n_border_cut", "analysed_area"
NO_OBJECTS, NO_VALUE, TOO_FEW = "no_objects", "no_defined_value", "too_few_objects"
NO_DIRECTION, NO_AREA, NO_BORDER = "no_direction", "no_area", "border_not_given"
# Below this length of the mean direction, rounding alone decides where it points; a mean this
# close to the full circle (as a share of it) is 0.
_CANCELLED = 1e-9


@owned("table", "reasons", "settings")
@dataclass(frozen=True)
class FieldSummary:
    """``table``: one row per image, its key and its numbers (``observation_unit``
    ``fov_summary``); ``reasons``: one row per missing number, with the image's key, the
    ``statistic`` (the column) and the ``reason``; ``settings``: how it was made."""

    table: pd.DataFrame
    reasons: pd.DataFrame
    settings: dict[str, Any]
    observation_unit: str = "fov_summary"


def _linear(values: np.ndarray, _: float) -> dict[str, float | str]:
    """The mean, median and SD of defined values."""
    if not len(values):
        return dict.fromkeys(_STATISTICS["linear"], NO_VALUE)
    sd = float(np.sqrt(mean_and_var(values)[1])) if len(values) > 1 else TOO_FEW
    return {"mean": float(values.mean()), "median": float(np.median(values)), "sd": sd}


def _angle(values: np.ndarray, period: float) -> dict[str, float | str]:
    """The circular mean, from 0 to below ``period``, and 1 minus the mean direction's length."""
    if not len(values):
        return dict.fromkeys(_CIRCULAR, NO_VALUE)
    direction = np.exp(2j * np.pi * values / period).mean()
    length = float(np.abs(direction))
    if length < _CANCELLED:
        return {"circular_mean": NO_DIRECTION, "circular_spread": 1.0}
    mean = float(np.angle(direction) / (2 * np.pi) * period % period)
    mean = 0.0 if period - mean < _CANCELLED * period else mean
    return {"circular_mean": mean, "circular_spread": max(0.0, 1.0 - length)}


_SUMMARY = {"linear": _linear, **dict.fromkeys(_ANGLES, _angle)}


def _checked_kinds(kinds: Mapping[str, Any]) -> dict[str, tuple[str, float]]:
    """Each feature's kind and period (1 for a feature without one)."""
    if not isinstance(kinds, Mapping) or not kinds:
        raise TypeError(f"kinds must map each feature to its kind, one of {list(_KINDS)}")
    found, problems = {}, []
    for feature, given in kinds.items():
        entry = given if isinstance(given, Mapping) else {"summary": given}
        kind, unit = entry.get("summary"), entry.get("angle_unit")
        if kind in _ANGLES and unit in _TURN:
            found[feature] = (kind, _ANGLES[kind] * _TURN[unit])
        elif kind in _KINDS and kind not in _ANGLES and unit is None:
            found[feature] = (kind, 1.0)
        else:
            problems.append(f"{feature!r} is {given!r}")
    if problems:
        raise ValueError(
            f"{listing(problems, 4)}: a kind is 'linear', 'position', 'embedding', 'none' or an "
            "angle with its unit (degrees or radians), such as {'summary': 'axial_angle', "
            "'angle_unit': 'degrees'} for the orientation of an axis and 'directional_angle' for "
            "a direction"
        )
    return found


def _one_set(objects: pd.DataFrame) -> dict[str, Any]:
    """The object set and patch set of the table, which must be one of each."""
    held = {c: list(objects[c].dropna().unique()) for c in _SETS if c in objects.columns}
    for column, sets in held.items():
        if len(sets) > 1:
            raise ValueError(
                f"the table holds several {column} ({listing(sets, 6)}), which cannot be counted "
                f"together: summarise the rows of each {column} apart"
            )
    return {c: sets[0] for c, sets in held.items() if sets}


def _warn_repeated_labels(objects: pd.DataFrame, named: Sequence[str]) -> None:
    """Say when one label stands twice in an image: the cell is counted twice."""
    if "label_id" in objects.columns:
        labelled = objects.loc[objects["label_id"].notna(), [*named, "label_id"]]
        twice = int(labelled.duplicated().sum())
        if twice:
            warnings.warn(
                f"{count(twice, 'row')} of the table repeat a label_id of the same image: each row "
                "is counted as a cell",
                UserWarning,
                stacklevel=3,
            )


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


def _counts(own: np.ndarray, border: np.ndarray | None, areas: np.ndarray) -> dict[str, list[Any]]:
    """Each image's count, those cut by the border in it, the analysed area and the density."""
    total = own if border is None else own + border
    known = np.isfinite(areas)
    return {
        COUNT: total.tolist(),
        BORDER: [NO_BORDER] * len(own) if border is None else border.tolist(),
        AREA: [float(a) if ok else NO_AREA for a, ok in zip(areas, known, strict=True)],
        DENSITY: [
            float(n / a) if ok else NO_AREA for n, a, ok in zip(total, areas, known, strict=True)
        ],
    }


def _border(images: pd.DataFrame, border_col: str | None) -> np.ndarray | None:
    """The cells each image lost to its border: whole numbers, given for every image."""
    if border_col is None:
        return None
    values = _numbers(images, border_col)
    if not (np.isfinite(values) & (values >= 0) & (values % 1 == 0)).all():
        raise ValueError(f"{border_col!r} must hold a count for every image, 0 for none")
    return values.astype(int)


def summarise_fields(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    kinds: Mapping[str, str | Mapping[str, Any]],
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
    sets = _one_set(data.objects)
    images, named = _images(data.objects, data.fovs, data.fov_key, planes)
    found = _image_of_each(data.objects, images, named)
    _warn_repeated_labels(data.objects, named)
    own = np.bincount(found, minlength=len(images))
    columns = _counts(own, _border(images, border_col), _areas(images, area_col))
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
        **sets,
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
        _SUMMARY[kind](values, period)
        if len(part)
        else dict.fromkeys(_STATISTICS[kind], NO_OBJECTS)
        for part, values in zip(parts, defined, strict=True)
    ]
    columns = {f"{feature}_{name}": [row[name] for row in found] for name in _STATISTICS[kind]}
    return {**columns, f"{feature}_n": [len(values) for values in defined]}


__all__ = ["FieldSummary", "summarise_fields"]
