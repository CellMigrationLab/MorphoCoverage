"""The JCS effect size in draws of a fixed number of observations, in words (private;
``contrast_text``).

A draw of ``n`` observations is taken without replacement. When ``n`` is nearly every one of a
side (``NEARLY_ALL``), each draw is the same data again: its spread is close to 0 and its sign
always that of the whole, whatever the data. Such a draw is not shown; draws
that take whole technical repeats with replacement do vary, and stay.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._control import versus
from .._style import SINGLE_LEVEL, low_to_high, span, table, wrap
from .._wording import folder_unit, number, percent, technical_words
from ..metadata import REPEAT_COLUMN
from ..schema import observation_words
from .object_rules import RANDOM_OBJECTS, WHOLE_FOVS
from .repeats_text import _range

# From this share of a side's observations on, a draw without replacement is nearly all of them: an
# engineering threshold (the spread of a mean is then under a third of its sampling error).
NEARLY_ALL = 0.9


def _name(row: dict[str, Any], repeat_col: str | None) -> str:
    """``LATS1 vs MOCK, repeat 1A``: the contrast, and its repeat when repeats are kept
    apart."""
    name = versus(row["condition"], row["control_condition"])
    # CellPatcher's "single" names a folder level the data did not have: no repeat to name.
    if not repeat_col or str(row[REPEAT_COLUMN]) == SINGLE_LEVEL:
        return name
    return f"{name}, repeat {row[REPEAT_COLUMN]}"


def _redrawn(contrast: Any) -> pd.Series:
    """Whether each row of ``contrast.effects`` is a draw worth reading (see the module)."""
    effects, key = contrast.effects, [REPEAT_COLUMN, "condition"]
    sides = contrast.table[[*key, "observations", "control_observations"]]
    held = {
        (str(repeat), str(condition)): min(first, second)
        for repeat, condition, first, second in sides.itertuples(index=False)
    }
    fewest = [held.get((str(r), str(c)), np.inf) for r, c in zip(*(effects[k] for k in key))]
    vary = effects["resampled"].notna() if "resampled" in effects else False
    return (effects["n_objects"] < NEARLY_ALL * np.asarray(fewest, float)) | vary


def _not_redrawn(words: str) -> str:
    return f"not shown: too few {words} to redraw"


def draws_short(contrast: Any, indent: int) -> list[str]:
    """The JCS effect size over the contrasts, and its same-sign shares per draw size."""
    words = observation_words(contrast.settings)[1]
    full = contrast.table["effect_full"].astype(float)
    full = full[np.isfinite(full)]
    if full.empty:
        return []
    n = len(contrast.table)
    head = (
        # Named for its paper, so said what it is (audit 10, A22).
        f"JCS effect size (Marcotti et al. 2026: treated mean minus control mean, over the "
        "control SD) from every "
        f"{observation_words(contrast.settings)[0]}: {_range(full)}"
        + (f" over the {n} contrasts" if n > 1 else "")
    )
    effects = contrast.effects
    if effects.empty:
        return [wrap(f"{head}.", indent, hang=indent + 2)]
    head += f"; in draws of a fixed number of {words}, the share of draws with that sign" + (
        " (lowest to highest contrast):" if n > 1 else ":"
    )
    rows = []
    effects = effects.assign(redrawn=_redrawn(contrast))
    for size, block in effects.groupby("n_objects", sort=True):
        by = {s: b for s, b in block.groupby("sampling")}
        cells = [str(int(size))]
        for sampling in (RANDOM_OBJECTS, WHOLE_FOVS):
            block_ = by.get(sampling, effects.iloc[:0])
            shares = block_.loc[block_["redrawn"], "same_sign"].dropna()
            none = _not_redrawn(words) if len(block_) and not block_["redrawn"].any() else "–"
            cells.append(span(shares, "percent") if len(shares) else none)
        taken = by[WHOLE_FOVS]["fields_treated"].dropna() if WHOLE_FOVS in by else []
        cells.append(f"{span(taken)} fields" if len(taken) else "–")
        rows.append(cells)
    columns = [words, f"random {words}", "whole fields", "whole fields took"]
    return [wrap(head, indent, hang=indent + 2), table(rows, columns, indent=indent + 2)]


def _draw_cells(
    row: dict[str, Any],
    size: Any,
    block: pd.DataFrame,
    repeat_col: Any,
    resampled: bool,
    words: str,
) -> list[str]:
    """One contrast's table row at one draw size: each sampling's median (IQR) and
    same-sign share, the fields taken and, when any draw resampled, the unit resampled."""
    by = block.set_index("sampling")
    cells = [_name(row, repeat_col), str(int(size))]
    for sampling in (RANDOM_OBJECTS, WHOLE_FOVS):
        if sampling not in by.index:
            cells.append("–")
            continue
        r = by.loc[sampling]
        if not r["redrawn"]:
            cells.append(_not_redrawn(words))
            continue
        quartiles = low_to_high(format(r["q25"], ".2f"), format(r["q75"], ".2f"))
        cell = f"{r['median']:.2f} ({quartiles})"
        if not pd.isna(r["same_sign"]):
            cell += f", {percent(r['same_sign'])}"
        cells.append(cell)
    whole = by.loc[WHOLE_FOVS] if WHOLE_FOVS in by.index else None
    taken = None if whole is None else whole["fields_treated"]
    cells.append("–" if taken is None or pd.isna(taken) else f"about {number(taken)}")
    if resampled:
        unit = None if whole is None else whole["resampled"]
        named = technical_words(unit)[1] if folder_unit(unit) else unit
        cells.append(named if isinstance(unit, str) else "fields only")
    return cells


def draw_rows(contrast: Any) -> tuple[list[list[str]], list[str]]:
    """Per contrast and draw size: the median (IQR) and same-sign share of each sampling."""
    words = observation_words(contrast.settings)[1]
    repeat_col = contrast.settings["repeat_col"]
    effects = contrast.effects.assign(redrawn=_redrawn(contrast))
    resampled = effects["resampled"].notna().any() if "resampled" in effects else False
    rows = []
    for row in contrast.table.to_dict("records"):
        same = (
            effects[REPEAT_COLUMN].isna()
            if pd.isna(row[REPEAT_COLUMN])
            else effects[REPEAT_COLUMN] == row[REPEAT_COLUMN]
        )
        own = effects[same & (effects["condition"] == row["condition"])]
        for size, block in own.groupby("n_objects", sort=True):
            rows.append(_draw_cells(row, size, block, repeat_col, resampled, words))
    columns = ["contrast", words, f"random {words}", "whole fields", "fields"]
    return rows, [*columns, *(["resampled"] if resampled else [])]
