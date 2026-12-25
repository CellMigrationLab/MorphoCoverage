"""The fewest values the cell-level test runs with (private;
``sampling_unit.contrast_cells``).

The test (owner, 2026-12-22, #788) runs for a condition only when it and
its control each hold at least ``MIN_PER_REPEAT`` values in a typical repeat (the median over
the repeats compared) and ``MIN_VALUES`` in total (``too_few_values``): with one value per
repeat, as a western blot gives, every normalised control value is 1, so d means nothing, and
with three values a side p cannot reach 0.05. Below either limit there is no d, p or q, the
test leaves its correction family, and the test on the repeat means decides alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .metadata import CONDITION_COLUMN, REPEAT_COLUMN

# The fewest values the test runs with, on the condition's side and on the control's (owner,
# 2026-12-22, #788): in a typical repeat (the median over the repeats compared) and in total.
MIN_PER_REPEAT = 2
MIN_VALUES = 5
ENOUGH_VALUES = (
    f"{MIN_PER_REPEAT} in a typical repeat (the median) and {MIN_VALUES} in total, for the "
    "condition and for its control"
)
# The status of a test not run below either limit (``too_few_values``).
TOO_FEW = f"too few values for the exploratory test, which needs {ENOUGH_VALUES}"
# What the data check says of the screen, before it is known whether the values allow it.
WHERE_ENOUGH = f"for the features with enough values ({ENOUGH_VALUES})"


def per_repeat(table: pd.DataFrame) -> pd.Series:
    """How many rows of the observation ``table`` each condition and biological repeat holds."""
    keys = [c for c in (CONDITION_COLUMN, REPEAT_COLUMN) if c in table]
    if not keys:
        return pd.Series([len(table)])
    return table.groupby(keys, dropna=False, observed=True).size()


def one_value_each(counts: Any) -> bool:
    """Whether every condition and repeat that holds a value holds exactly one (``counts``: the
    values of each), as a western blot gives: the notes on the values within a repeat, their
    number, spread and fields, then do not apply and are left out. The one test of it."""
    held = np.asarray(counts, dtype=float)
    held = held[held > 0]
    return bool(held.size) and float(held.max()) == 1


def repeats_compared(by_t: Mapping[Any, Any], by_c: Mapping[Any, Any]) -> list[Any]:
    """The repeats where the condition and its control both hold a value (each side: repeat ->
    values): those the limits count, and those a test across repeats can pair."""
    return [r for r, x in by_t.items() if len(x) and len(by_c.get(r, ()))]


def too_few_values(
    by_t: Mapping[Any, Any],
    by_c: Mapping[Any, Any],
    held: tuple[list[int], list[int]] | None = None,
) -> bool:
    """Whether the condition or its control holds too few values for the cell-level test: fewer
    than ``MIN_PER_REPEAT`` in a typical repeat (the median over ``repeats_compared``), or than
    ``MIN_VALUES`` in total. The one rule every reader of the test follows. ``held``: the values
    in each repeat of the two sides when they are compared over the whole table, so not by
    repeat (``_units.values_per_repeat``)."""
    both = repeats_compared(by_t, by_c)
    sides = held or ([len(by_t[r]) for r in both], [len(by_c[r]) for r in both])
    return any(sum(n) < MIN_VALUES or np.median(n) < MIN_PER_REPEAT for n in sides)


def untested(by_t: Mapping[Any, Any], every: Mapping[Any, Any]) -> dict[str, Any]:
    """``trusted_test``'s answer when it is not run: no d and no p, the values counted."""
    return {
        "d": np.nan,
        "p": np.nan,
        "normalised": False,
        "balanced": False,
        "unresolved": False,
        "too_few": True,
        "observations": sum(len(x) for x in by_t.values()),
        "control_observations": sum(len(x) for x in every.values()),
        "retest": [],
        "permutations": np.nan,
    }


def not_run(cells: Any) -> set[Any]:
    """The conditions of a cell table (``cell_table``) whose test was not run, for too few
    values; empty without a table."""
    if cells is None or not len(cells) or "too_few_values" not in cells:
        return set()
    return set(cells.loc[cells["too_few_values"].astype(bool), "condition"])


def none_run(cells: Any) -> bool:
    """Whether a cell table has conditions and too few values left the test run for none."""
    return cells is not None and len(cells) > 0 and len(not_run(cells)) == len(cells)
