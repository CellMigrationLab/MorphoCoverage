"""The fields that would show a difference, in words: a rounded range for 1 experiment of 2 and
for 4 of 5 (owner, 25 December 2026), from the columns ``contrast_sampling`` projects."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .contrast_sampling import MORE_WELLS

# The projected fields of a comparison: the range that shows it in 1 experiment of 2, and in 4
# of 5.
NEEDED_COLUMNS = ("fields_low", "fields_high", "power_fields_low", "power_fields_high")


def fields_needed(rows: pd.DataFrame) -> dict[str, float]:
    """The projected fields over the comparisons ``rows`` that more fields would resolve: the
    lowest low and the highest high of each range (NaN without any)."""
    return {
        column: float(rows[column].min() if column.endswith("low") else rows[column].max())
        if len(rows)
        else np.nan
        for column in NEEDED_COLUMNS
    }


def _step(fields: float) -> int:
    """What a number of fields is rounded to: whole to 20, fives to 100, tens to 200, fifties
    to 1,000, and so on; the projection is no finer."""
    tens = 10 ** max(int(np.log10(max(fields, 1))) - 1, 0)
    return tens if fields < 20 * tens else 5 * tens


def rounded_fields(low: float, high: float) -> str:
    """A projected range of fields, rounded outwards: ``55 to 85``, ``30``, ``110 or more``."""
    least = int(low // _step(low) * _step(low))
    if np.isinf(high):
        return f"{least} or more"
    most = int(np.ceil(high / _step(high)) * _step(high))
    return f"{least} to {most}" if low < high and least < most else f"{most}"


def _half_and_most(needed: Mapping[str, float]) -> tuple[str, str | None]:
    """The rounded ranges for 1 experiment of 2 and 4 of 5 (``None``: no number of fields)."""
    low, high, power_low, power_high = (float(needed[column]) for column in NEEDED_COLUMNS)
    most = None if np.isinf(power_low) else rounded_fields(power_low, power_high)
    return rounded_fields(low, high), most


def fields_short(needed: Mapping[str, float], fields: str) -> str:
    """The fields that would show a difference, for a table's cell: ``about 55 to 85 fields a
    side for 1 experiment of 2, 110 to 170 for 4 of 5``."""
    half, most = _half_and_most(needed)
    rest = f"{most} for 4 of 5" if most else f"for 4 of 5 {MORE_WELLS}"
    return f"about {half} {fields} a side for 1 experiment of 2, {rest}"


def fields_sentence(rows: pd.DataFrame, fields: str, where: str = "") -> str:
    """The fields that would show the comparisons ``rows``, in a sentence (owner, 25 December
    2026): ``about 21 images a side would show it in 1 experiment of 2, about 42 in 4 of 5, if
    the difference is as large as seen here``."""
    half, most = _half_and_most(fields_needed(rows))
    one = len(rows) == 1
    said = (
        f"about {half} {fields} a side{where} would show {'it' if one else 'each'} in "
        "1 experiment of 2"
        + (f", about {most} in 4 of 5" if most else "")
        + f", if the {'difference is' if one else 'differences are'} as large as seen here"
    )
    return said if most else f"{said}; 4 of 5 needs {MORE_WELLS}"


__all__ = ["NEEDED_COLUMNS", "fields_needed", "fields_sentence", "fields_short", "rounded_fields"]
