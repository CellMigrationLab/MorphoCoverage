"""Shared helpers of the sampling-unit checks (private).

Shared-private: ``validated``, ``groups``, ``matching_groups`` and
``no_match_message`` are used by the modules of ``sampling_unit`` (the fields'
canonical order is ``schema.canonical_fields``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import pandas as pd

from .._control import control_text, group_matches
from .._seeds import group_key
from ..data_check import validate_input_tables
from ..evaluator import iter_analysis_groups
from ..metadata import column_names
from ..schema import ValidatedInput


def validated(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    feature_cols: Sequence[str],
    fov_col: str | None,
    group_cols: Sequence[str] | None,
    observation_unit: str | None,
) -> ValidatedInput:
    """The linked tables, validated as every other analysis validates them."""
    return validate_input_tables(
        objects,
        fovs=fovs,
        feature_cols=column_names(feature_cols, "feature_cols"),
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
    )


class Groups(list):
    """The independent analysis groups, as ``(group, data)`` pairs, found by their key."""

    @cached_property
    def by_key(self) -> dict[str, ValidatedInput]:
        """The data of each group by its ``group_key``."""
        return {group_key(group): data for group, data in self}


def groups(data: ValidatedInput) -> Groups:
    """The independent analysis groups of ``data``."""
    return Groups(iter_analysis_groups(data))


def matching_groups(
    all_groups: list[tuple[dict[str, Any], ValidatedInput]],
    selector: Mapping[str, Any],
    name: str,
) -> list[dict[str, Any]]:
    """The groups whose FOV metadata match ``selector`` (for example controls)."""
    if not isinstance(selector, Mapping) or not selector:
        raise ValueError(f"{name} must be a non-empty mapping of FOV-table column to value")
    chosen = []
    for group, data in all_groups:
        missing = [c for c in selector if c not in data.fovs.columns]
        if missing:
            raise ValueError(f"{name} names columns absent from the FOV table: {missing}")
        if group_matches(data.fovs, selector):  # a tuple accepts any of its values
            chosen.append(group)
    if not chosen:
        raise ValueError(no_match_message(all_groups, selector, name))
    return chosen


def no_match_message(
    all_groups: list[tuple[dict[str, Any], ValidatedInput]],
    selector: Mapping[str, Any],
    name: str,
) -> str:
    """Why ``selector`` matched no group, with the values its first column holds."""
    column = next(iter(selector))
    present = sorted(
        {
            str(v)
            for _, data in all_groups
            if column in data.fovs
            for v in data.fovs[column].unique()
        }
    )
    return (
        f"no analysis group matches {name} {control_text(selector)}; {column!r} holds "
        f"{present[:8]} "
        "(values are matched exactly, case and spaces included)"
    )
