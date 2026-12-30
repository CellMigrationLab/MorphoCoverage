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
from ..sampling_unit.whole_table import WholeTable
from ._html_heatmap import (
    _CELL_H,
    _CELL_W,
    ROW_NAME,
    _control_square,
    _frame,
    _label,
    _square,
    _static,
    _switched,
)
from ._html_render import legend_box, legend_line
from ._html_similar import Clusters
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


def _rows(whole: WholeTable, parts: WholeTable | None) -> list[str]:
    """The tables, each followed by its parts."""
    held = [] if parts is None else list(dict.fromkeys(parts.tests["table"]))
    return [
        row
        for name in dict.fromkeys(whole.tests["table"])
        for row in (name, *(part for part in held if part.startswith(f"{name}{PART}")))
    ]


def _clusters(result: Any, rows: list[str]) -> Clusters | None:
    """The clustered order of the ``rows`` and of the conditions (``_similarity``); ``None`` when
    it was not made of these rows."""
    held = result.results.get("similarity")
    if held is None or held.table_tree is None or set(held.tables) != set(rows):
        return None
    return Clusters(held.tables, held.table_tree, held.found, held.control, rows=", tables")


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
            comparison_label(c, k) if several else c
            for c, k in zip(tests["condition"], tests["control"], strict=True)
        ]
        squares |= _squares(tests.assign(shown=labels), set(held.significant().index))
    rows, cols = _rows(whole, parts), list(dict.fromkeys(shown for _, shown in squares))
    against = "its control" if several else str(whole.tests["control"].iloc[0])
    said = [[squares.get((row, col), (np.nan, "", "")) for col in cols] for row in rows]
    # The control has a grey column of its own, when it is the same for all, as above.
    best = [*([] if several else [None]), *range(len(cols))]
    clusters = _clusters(result, rows)
    drawn = _drawn(said, rows, cols, (best, against))
    if clusters is not None:
        drawn = _switched(drawn, said, rows, cols, (clusters, best, against), SAID["switch"])
    figures = _static(
        said, rows, (cols, best, against), False, clusters, "whole_tables", SAID["switch"][0]
    )
    paper = SAID["paper"].format(against=against, parts=SAID["paper, parts"] if parts else "")
    lines = [legend_line(symbol, SAID[key]) for symbol, key in _LEGEND]
    how = []
    if clusters is not None:
        paper += f" {clusters.words(cols)}"
        how = [clusters.legend(result.setup.unit_words, cols)]
    legend = legend_box(("", "".join(lines)), *how, more=legend_text(html.escape(paper)))
    return (
        f'<h3>{SAID["title"]}</h3><p class="note">{SAID["split" if parts else "one"]}</p>'
        f"{drawn}{legend}{printed(figures, folder, [(name, 'Data (CSV)')])}"
    )


def _drawn(
    said: list[list[tuple[float, str, str]]],
    rows: list[str],
    cols: list[Any],
    order: tuple[list[int | None], str],
) -> str:
    """The figure as an SVG: a row for each table, its parts under it."""
    best, against = order
    title = f"condition, against {html.escape(against)}"
    across = [against if c is None else cols[c] for c in best]
    left, top, parts = _frame(rows, across, (SAID["rows"], title), SAID["title"])
    for i, name in enumerate(rows):
        y = top + i * _CELL_H
        at = left - 8, y + _CELL_H / 2 + 4
        parts.append(_label(*at, name, "hm-row", ' text-anchor="end"', ROW_NAME))
        for j, c in enumerate(best):
            corner = left + j * _CELL_W, y
            parts.append(
                _control_square(against, corner) if c is None else _square(said[i][c], corner)
            )
    return f'<div class="heatmap-scroll">{"".join(parts)}</svg></div>'


_LEGEND = (("0.00", "distance"), ("✓", "tick"), ("–", "dash"))
