"""The fields that would show a difference, for the words of the plan: how many are within reach
and how a number is rounded, from the columns ``contrast_sampling`` projects."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._cell_chance import equal_sides
from .contrast_sampling import PRACTICAL


def wells_a_side(rows: pd.DataFrame) -> float:
    """The most wells a side of any comparison of ``rows`` (0 when none is recorded)."""
    wells = rows.reindex(columns=["technical", "control_technical"]).to_numpy(float)
    return float(np.nan_to_num(wells).max(initial=0))


def fields_within_reach(rows: pd.DataFrame) -> pd.Series:
    """``PRACTICAL`` times the fields a side each comparison of ``rows`` acquired, beyond which no
    number is given (``inf`` when the table does not hold them)."""
    if not {"fields", "control_fields"} <= set(rows):
        return pd.Series(np.inf, index=rows.index)
    sides = zip(rows["fields"].astype(float), rows["control_fields"].astype(float), strict=True)
    return pd.Series([PRACTICAL * equal_sides(*pair) for pair in sides], rows.index, dtype=float)


def _step(fields: float) -> int:
    """What a number of fields is rounded to: whole to 20, fives to 100, tens to 200, fifties
    to 1,000, and so on; the projection is no finer."""
    tens = 10 ** max(int(np.log10(max(fields, 1))) - 1, 0)
    return tens if fields < 20 * tens else 5 * tens


def rounded_fields(fields: float) -> int:
    """A projected number of fields, rounded up: never below the fields already imaged."""
    return int(np.ceil(fields / _step(fields)) * _step(fields))


__all__ = [
    "fields_within_reach",
    "rounded_fields",
    "wells_a_side",
]
