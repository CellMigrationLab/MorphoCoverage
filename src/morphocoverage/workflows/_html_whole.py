"""The other feature tables against the control, on the page (private; ``html_report``): the figure
of how far each table, read whole, lies from the control, and each of its channels alone where the
columns name one (``_whole_table.table_parts``).
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._control import comparison_label
from .._wording import p_value
from ..plots_overview import Grid, features_figure
from ..sampling_unit.whole_table import WholeTable
from ._html_heatmap import _CELL_H, _CELL_W, ROW_NAME, _frame, _label, _square
from ._html_render import legend_box, legend_line
from ._html_static import legend_text, printed
from ._whole_table import PART, TEXT, save_whole_table

SAID = TEXT.whole_figure


def _squares(tests: pd.DataFrame, reproducible: set[Any]) -> dict[tuple[Any, Any], Any]:
    """Each table and comparison: its distance, its text and what it says on hover."""
    squares = {}
    for row in tests.itertuples():
        far = float(row.effect) if pd.notna(row.effect) else np.nan
        shown = f"{far:.2f}" if np.isfinite(far) else "–"
        tip = SAID["hover"].format(table=row.table, condition=row.shown, distance=shown)
        if pd.notna(row.p_repeats):
            tip += SAID["hover, p"].format(p=p_value(row.p_repeats))
        mark = " ✓" if row.Index in reproducible else ""
        squares[row.table, row.shown] = far, shown + mark, tip
    return squares


def _drawn(squares: dict[Any, Any], rows: list[str], cols: list[str], title: str) -> str:
    """The figure as an SVG: a row for each table, its parts under it."""
    titles = SAID["rows"], html.escape(title)
    left, top, parts = _frame(rows, cols, titles, SAID["title"])
    for i, name in enumerate(rows):
        y = top + i * _CELL_H
        at = left - 8, y + _CELL_H / 2 + 4
        parts.append(_label(*at, name, "hm-row", ' text-anchor="end"', ROW_NAME))
        parts += [
            _square(squares[name, col], (left + j * _CELL_W, y))
            for j, col in enumerate(cols)
            if (name, col) in squares
        ]
    return f'<div class="heatmap-scroll">{"".join(parts)}</svg></div>'


def _rows(whole: WholeTable, parts: WholeTable | None) -> list[str]:
    """The tables, each followed by its parts."""
    held = [] if parts is None else list(dict.fromkeys(parts.tests["table"]))
    return [
        row
        for name in dict.fromkeys(whole.tests["table"])
        for row in (name, *(part for part in held if part.startswith(f"{name}{PART}")))
    ]


def whole_section(result: Any, folder: Path) -> str:
    """The figure, its legend and its files (the CSV in ``folder``); empty without a test."""
    whole, parts = (result.results.get(key) for key in ("whole_table", "whole_parts"))
    if whole is None or not len(whole.tests):
        return ""
    name = save_whole_table(whole, folder, parts)
    several = whole.tests["control"].nunique() > 1
    squares = {}
    for held in filter(None, (whole, parts)):
        tests = held.tests.reindex(columns=[*held.tests.columns.union(["effect", "p_repeats"])])
        labels = [
            comparison_label(c, k) if several else str(c)
            for c, k in zip(tests["condition"], tests["control"], strict=True)
        ]
        squares |= _squares(tests.assign(shown=labels), set(held.significant().index))
    rows, cols = _rows(whole, parts), list(dict.fromkeys(shown for _, shown in squares))
    against = "its control" if several else str(whole.tests["control"].iloc[0])
    title = f"condition, against {against}"
    empty = np.nan, "", ""
    grid = [[squares.get((row, col), empty) for col in cols] for row in rows]
    figure = features_figure(
        Grid(
            rows,
            cols,
            np.array([[s[0] for s in line] for line in grid], dtype=float),
            [[s[1] for s in line] for line in grid],
        )
    )
    split = parts is not None
    note = SAID["split" if split else "one"]
    paper = SAID["paper"].format(against=against, parts=SAID["paper, parts"] if split else "")
    legend = legend_box(
        ("", "".join(legend_line(symbol, SAID[key]) for symbol, key in _LEGEND)),
        more=legend_text(html.escape(paper)),
    )
    files = printed({"whole_tables": (figure, "")}, folder, [(name, "Data (CSV)")])
    return (
        f'<h3>{SAID["title"]}</h3><p class="note">{note}</p>'
        f"{_drawn(squares, rows, cols, title)}{legend}{files}"
    )


_LEGEND = (("0.00", "distance"), ("✓", "tick"), ("–", "dash"))
