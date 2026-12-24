"""``feature_discovery`` when no biological repeat holds a condition and its control (private).

As when each condition comes from different patients: nothing can be paired, so no test across
repeats runs. The observations are then compared with the control's over the whole table, as the
report does for such a design (owner, 12 and 23 December 2026, #793): Cohen's d and the
randomization test, labelled exploratory, every note naming why the paired test is missing
(``W_REFERENCE_UNPAIRED``). The difference between the repeats is part of these numbers.

Shared-private: used by ``discovery``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypeVar

import pandas as pd

from .._acquisition import ACQUISITION
from .._statistics_roles import unpaired_note
from .._unpaired import UNPAIRED
from .._unpaired_tables import screen_groups, without_repeats
from .._wording import UNPAIRED_COLUMN, UNPAIRED_KEY
from ..metadata import REPEAT_COLUMN, REPEAT_GROUP_COLUMN
from ..schema import ValidatedInput
from ._screen_opening import ScreenRequest

Found = TypeVar("Found")  # a ``FeatureDiscovery``


def nothing_paired(settings: Mapping[str, Any], request: ScreenRequest) -> bool:
    """Whether every condition was left out because it shares no biological repeat with its
    control. False when some were compared, or when the control itself names a repeat."""
    imaged = {item["condition"] for item in settings["uncompared_repeats"] if not item["compared"]}
    return (
        settings["repeat_col"] is not None
        and bool(settings["unpaired"])
        and set(settings["unpaired"]) == imaged
        and "reason" in settings  # no row: nothing was compared
        and settings["repeat_col"] not in (request.control or {})
    )


def whole_table(
    data: ValidatedInput, request: ScreenRequest
) -> tuple[pd.DataFrame, pd.DataFrame, ScreenRequest]:
    """The validated tables without biological repeats, and the request that reads them. A
    column of the caller's own naming the repeats is only no longer read as one."""
    if request.repeat_col not in (REPEAT_GROUP_COLUMN, REPEAT_COLUMN):
        return data.objects, data.fovs, replace(request, repeat_col=None)
    groups = screen_groups(request.group_cols, data.fovs, UNPAIRED_COLUMN)
    tables = [without_repeats(t, UNPAIRED_COLUMN) for t in (data.objects, data.fovs)]
    return (*tables, replace(request, group_cols=groups))


def as_unpaired(found: Found, known: Mapping[str, Any]) -> Found:
    """``found`` with the code of the missing pairing in its settings and notes, and the
    acquisition of ``known``: the same fields, one of their columns under another name."""
    settings = {**found.settings, ACQUISITION: known[ACQUISITION], UNPAIRED_KEY: UNPAIRED}
    return replace(found, tests=unpaired_note(found.tests, UNPAIRED), settings=settings)


__all__ = ["as_unpaired", "nothing_paired", "whole_table"]
