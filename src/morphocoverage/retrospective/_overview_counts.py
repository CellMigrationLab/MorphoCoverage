"""What the dataset overview counts (private; ``overview``): the observations of each field, the
fields of each condition and repeat, and the values within a field."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .._acquisition_scope import refuse_result_names
from ..metadata import WITHIN_FOV_METADATA_COLUMNS, sorted_labels
from ..schema import ValidatedInput, fov_positions

LAYOUT = ("fields", "objects", "empty_fields", "technical_repeats")


def within_field_values(data: Any) -> dict[str, tuple[int, int]]:
    """For each within-field coordinate that varies within a field: its fewest and most values."""
    planes = {}
    key = list(data.fov_key)
    for axis in WITHIN_FOV_METADATA_COLUMNS:
        if axis not in data.objects.columns or axis in data.feature_cols:
            continue
        per_field = data.objects.groupby(key, sort=False, dropna=False)[axis].nunique()
        if len(per_field) and int(per_field.max()) > 1:
            planes[axis] = (int(per_field.min()), int(per_field.max()))
    return planes


def field_counts(data: ValidatedInput) -> pd.DataFrame:
    """The FOV table with each field's observations (``objects``, 0 if none) and whether it
    holds none (``empty_fields``), for the overview and notebook; such group names refused."""
    names = [*data.group_cols, *data.fov_key]
    refuse_result_names(names, ("objects", "empty_fields"), "field count", "group_cols or fov_col")
    positions = fov_positions(data, data.fovs)
    per_field = pd.Series(positions[positions >= 0]).value_counts()
    table = data.fovs.copy()
    table["objects"] = [int(per_field.get(i, 0)) for i in range(len(table))]
    table["empty_fields"] = table["objects"] == 0
    return table


def layout_of(
    table: pd.DataFrame, keys: list[str], technical_col: str | None, first: Any
) -> pd.DataFrame:
    """The fields, empty fields, observations (and technical repeats) per condition and
    repeat (``keys``), the control ``first``, then sorted labels."""
    aggregations = {
        "fields": ("objects", "size"),
        "empty_fields": ("empty_fields", "sum"),
        "objects": ("objects", "sum"),
    }
    if technical_col is not None:
        aggregations["technical_repeats"] = (technical_col, "nunique")
    if not keys:
        return pd.DataFrame(columns=list(aggregations))
    grouped = table.groupby(keys, sort=False, dropna=False, observed=True)  # acquired only
    layout = grouped.agg(**aggregations).reset_index()
    layout["empty_fields"] = layout["empty_fields"].astype(int)
    # The control first, then sorted labels: the row order of the tables is not data.
    ranks = [
        layout[col].map({v: i for i, v in enumerate(sorted_labels(layout[col], first))})
        for col in keys
    ]
    order = sorted(range(len(layout)), key=lambda i: tuple(int(r.iloc[i]) for r in ranks))
    return layout.iloc[order].reset_index(drop=True)


def overview_counts(
    data: ValidatedInput,
    table: pd.DataFrame,
    keys: list[str],
    columns: tuple[str | None, str | None, str | None],
) -> dict[str, int]:
    """The counts of the overview; ``columns`` are the condition, repeat and technical-repeat
    columns found (None when absent)."""
    condition_col, repeat_col, technical_col = columns
    if technical_col is None:
        technical_repeats = 0
    else:
        technical_repeats = len(table[[*keys, technical_col]].drop_duplicates())
    return {
        "objects": len(data.objects),
        "fields": len(data.fovs),
        "empty_fields": int(table["empty_fields"].sum()),
        "features": len(data.feature_cols),
        "conditions": int(table[condition_col].nunique(dropna=False)) if condition_col else 0,
        "repeats": int(table[repeat_col].nunique(dropna=False)) if repeat_col else 0,
        "technical_repeats": technical_repeats,
        "groups": len(data.fovs.loc[:, list(data.group_cols)].drop_duplicates())
        if data.group_cols
        else 1,
    }


__all__ = ["LAYOUT", "field_counts", "layout_of", "overview_counts", "within_field_values"]
