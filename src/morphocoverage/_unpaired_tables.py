"""Tables read without biological repeats, for the exploratory screen (private).

When no repeat can be paired with the control, the screen compares each condition with the
control over the whole table: the repeats' labels move to a column of another name, which groups
the fields as a well does and pairs nothing.

Shared-private: used by ``workflows._pairing`` (the report's screen) and
``sampling_unit.discovery`` (``feature_discovery`` called on an unpaired design).
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from ._repeat_groups import refuse_screen_column
from .metadata import MORPHOBRICKS_GROUP_COLUMNS, REPEAT_COLUMN, REPEAT_GROUP_COLUMN


def without_repeats(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """``table`` with its repeats' labels in ``column`` and without ``repeat_group``."""
    refuse_screen_column(table)  # the coded refusal, never a column overwritten
    table = table.drop(columns=[c for c in (REPEAT_GROUP_COLUMN,) if c in table.columns])
    return table.rename(columns={REPEAT_COLUMN: column})


def screen_groups(
    group_cols: Sequence[str] | None, fovs: pd.DataFrame, column: str
) -> tuple[str, ...]:
    """The analysis groups of the screen: those declared (by default the MorphoBricks columns
    the FOV table holds), the repeats under their screen name (``column``), the repeat group
    left out."""
    if group_cols is None:
        group_cols = [c for c in MORPHOBRICKS_GROUP_COLUMNS if c in fovs.columns]
    renamed = (column if c == REPEAT_COLUMN else c for c in group_cols)
    return tuple(dict.fromkeys(c for c in renamed if c != REPEAT_GROUP_COLUMN))


__all__ = ["screen_groups", "without_repeats"]
