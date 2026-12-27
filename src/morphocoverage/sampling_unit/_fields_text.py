"""The fields that would show a difference, in words: a rounded range for 1 experiment of 2 and
for 4 of 5 (owner, 25 December 2026), from the columns ``contrast_sampling`` projects."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ._cell_chance import equal_sides
from .contrast_sampling import LESS_OFTEN, MORE_WELLS_HERE, PRACTICAL

# Said once where ranges are given: what they hold, and what they do not.
RANGE_NOTE = (
    "The range comes from the calculation's random draws; another pilot experiment could give "
    "another number."
)


def _ends(rows: pd.DataFrame, name: str) -> dict[str, float]:
    """The lowest low, the highest high (``inf``: or more) and the largest number known of the
    projected ranges ``name`` of ``rows`` (NaN without any)."""
    ends = rows[[f"{name}_low", f"{name}_high"]].to_numpy(float)
    known = ends[np.isfinite(ends)]
    if not len(known):
        return dict.fromkeys((f"{name}_low", f"{name}_high", f"{name}_most"), np.nan)
    low, most = float(known.min()), float(known.max())
    return {
        f"{name}_low": low,
        f"{name}_high": np.inf if np.isinf(ends).any() else most,
        f"{name}_most": most,
    }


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


def fields_needed(rows: pd.DataFrame) -> dict[str, float]:
    """The projected fields over the comparisons ``rows`` that more fields would resolve
    (``_ends``), those that no number of fields shows in 4 of 5 (``never_4_of_5``) or none within
    reach (``beyond_4_of_5``) counted apart, and the most wells a side of any. A range for 4 of 5
    that ends beyond reach has no upper end."""
    low, high = (rows[f"power_fields_{end}"].astype(float) for end in ("low", "high"))
    reach = fields_within_reach(rows)
    never = np.isinf(low)
    beyond = ~never & (low > reach)
    powered = rows.assign(power_fields_high=high.mask(high > reach, np.inf))
    return {
        **_ends(rows, "fields"),
        **_ends(powered[~never & ~beyond], "power_fields"),
        "never_4_of_5": int(never.sum()),
        "beyond_4_of_5": int(beyond.sum()),
        "wells_a_side": wells_a_side(rows),
    }


def _step(fields: float) -> int:
    """What a number of fields is rounded to: whole to 20, fives to 100, tens to 200, fifties
    to 1,000, and so on; the projection is no finer."""
    tens = 10 ** max(int(np.log10(max(fields, 1))) - 1, 0)
    return tens if fields < 20 * tens else 5 * tens


def rounded_fields(fields: float) -> int:
    """A projected number of fields, rounded up: never below the fields already imaged."""
    return int(np.ceil(fields / _step(fields)) * _step(fields))


def _range(needed: Mapping[str, Any], name: str) -> str:
    """A projected range: ``55 to 85``, ``30``, ``110 or more``, ``25 to 80 or more``."""
    low, most = (rounded_fields(needed[f"{name}_{end}"]) for end in ("low", "most"))
    said = f"{low} to {most}" if low < most else f"{low}"
    return f"{said} or more" if np.isinf(needed[f"{name}_high"]) else said


def _four_of_five(needed: Mapping[str, Any], fields: str) -> tuple[str, str, str]:
    """For 4 of 5: the range (empty when no number is given for any), what to add with
    several wells a side, whose differences these few wells do not show in full, and the
    comparisons that need wells instead, or more ``fields`` than are within reach."""
    several = f" ({LESS_OFTEN})" if needed["wells_a_side"] > 1 else ""
    given = not np.isnan(needed["power_fields_low"])
    others = [
        (needed["never_4_of_5"], MORE_WELLS_HERE),
        (needed["beyond_4_of_5"], f"more than {PRACTICAL} times the {fields}"),
    ]
    others = [(many, what) for many, what in others if many]
    every = not given and len(others) == 1
    rest = "; ".join(
        f"{'' if every else f'for {many} of them, '}4 of 5 needs {what}" for many, what in others
    )
    return _range(needed, "power_fields") if given else "", several, rest


def fields_short(needed: Mapping[str, Any], fields: str, where: str = "") -> str:
    """The fields that would show a difference, for a table's cell: ``about 55 to 85 fields a
    side for 1 experiment of 2, 110 to 170 for 4 of 5``."""
    most, several, rest = _four_of_five(needed, fields)
    said = f"about {_range(needed, 'fields')} {fields} a side{where} for 1 experiment of 2"
    return "; ".join(filter(None, [f"{said}, {most} for 4 of 5{several}" if most else said, rest]))


def fields_sentence(rows: pd.DataFrame, fields: str, where: str = "") -> str:
    """The fields that would show the comparisons ``rows``, in a sentence (owner, 25 December
    2026): ``about 21 images a side would show it in 1 experiment of 2, about 42 in 4 of 5, if
    the difference is as large as seen here``."""
    needed = fields_needed(rows)
    most, several, rest = _four_of_five(needed, fields)
    one = len(rows) == 1
    said = (
        f"about {_range(needed, 'fields')} {fields} a side{where} would show "
        f"{'it' if one else 'each'} in 1 experiment of 2"
        + (f", about {most} in 4 of 5{several}" if most else "")
        + f", if the {'difference is' if one else 'differences are'} as large as seen here"
    )
    return f"{said}; {rest}" if rest else said


__all__ = [
    "RANGE_NOTE",
    "fields_needed",
    "fields_sentence",
    "fields_short",
    "fields_within_reach",
    "rounded_fields",
    "wells_a_side",
]
