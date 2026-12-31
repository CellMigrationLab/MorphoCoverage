"""The static figures of what the report page draws in the browser: the closest neighbours of each
condition, how far apart the conditions are, every feature against the control (best-ranked first
or clustered) and how much each result moves with the number of fields (private).

Each takes the numbers the page already shows: nothing is calculated here. Figures are
``matplotlib.figure.Figure`` objects built without pyplot, as in ``plots``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ._palette import GREY, INK, MUTED, style_axes
from ._wording import percent
from .plots_pairwise import _ink, d_colour, format_p, p_colour

_LINK = "#1d5fa8"  # a branch to trust, as on the page
_LIMIT = "#c2410c"
_NEAR, _FAR = to_rgb("#1f5fa8"), to_rgb("#f0efec")
_SAME = to_rgb("#dcdcdc")  # a condition with itself
# With more squares than this, a heatmap shows its colours only.
_WRITTEN = 1500
PAGE = 7.0  # inches, the width of a journal page
Branches = Sequence[Mapping[str, Any]]


class Bar(NamedTuple):
    """The closest neighbours of one condition: the shares of its ``repeats``, their median
    ``share`` and what chance gives."""

    name: str
    share: float
    chance: float
    repeats: list[float]
    colour: str


class Rank(NamedTuple):
    """How well one set of features separates the conditions: its ``score`` and the score of each
    condition or comparison, by its name (``each``; none: a score of the whole)."""

    name: str
    score: float
    each: dict[str, float]

    @property
    def span(self) -> tuple[float, float]:
        """The line of its row: from the lowest of ``each`` to the highest, else from 0."""
        values = list(self.each.values()) or [0.0, self.score]
        return min(values), max(values)


_ACROSS = 4  # panels in a line
# One hue, as one question is asked: the mean dark, the comparisons light (the page's own blue).
_MEAN, _EACH = "#1c5cab", "#84b9f3"


def neighbours_figure(panels: Mapping[str, Sequence[Bar]]) -> Figure:
    """The share of the closest neighbours from the same condition, a bar for each condition and a
    panel for each set of features (its name), the conditions in the order of the first."""
    names = [bar.name for bar in next(iter(panels.values()))]
    across, down = min(len(panels), _ACROSS), -(-len(panels) // _ACROSS)
    width = 5.0 if across == 1 else min(PAGE, 1.2 + 2.0 * across)
    figure = Figure(figsize=(width, (0.9 + 0.28 * len(names)) * down), layout="constrained")
    axes = figure.subplots(down, across, sharey=True, squeeze=False).ravel()
    for ax, (name, bars) in zip(axes, panels.items(), strict=False):
        held = {bar.name: bar for bar in bars}
        _draw_neighbours(ax, [held.get(own) for own in names], names, few=across > 1)
        if len(panels) > 1:
            ax.set_title(name, fontsize=9)
    for ax in axes[len(panels) :]:
        ax.axis("off")
    label = axes[0].set_xlabel if len(panels) == 1 else figure.supxlabel
    label("closest neighbours from its own condition", fontsize=9)
    return figure


class Ranking(NamedTuple):
    """One graph of the ranking: its ``title``, the words under its ``axis``, its rows (``ranks``)
    and whether the score has a ``limit`` of 1."""

    title: str
    axis: str
    ranks: list[Rank]
    limit: bool

    @property
    def ticks(self) -> list[float]:
        """The marks of the axis, the first and the last its ends: always with 0, and lower when a
        comparison is below it."""
        scores = [score for rank in self.ranks for score in (rank.score, *rank.span)]
        if self.limit:
            return [i / 4 for i in range(min(0, math.floor(min(scores) * 4)), 5)]
        marks = MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(min(0, *scores), max(0, *scores))
        return [round(float(mark), 6) for mark in marks]

    def said(self, score: float) -> str:
        """``score`` as written: small ones need their second decimal."""
        return f"{score:.2f}" if self.ticks[-1] < 5 else f"{score:.1f}"


def ranking_figure(rankings: Sequence[Ranking]) -> Figure:
    """How well each set of features separates the conditions, a graph for each score."""
    rows = [len(ranking.ranks) + 2 for ranking in rankings]
    figure = Figure(figsize=(5.6, 0.36 * sum(rows)), layout="constrained")
    axes = figure.subplots(len(rankings), 1, squeeze=False, height_ratios=rows).ravel()
    for ax, ranking in zip(axes, rankings, strict=True):
        _draw_ranking(ax, ranking)
    return figure


def _draw_ranking(ax: Any, ranking: Ranking) -> None:
    """A row for each set of features: a large dot for its score, written at the right, and a small
    one for each comparison."""
    ring = {"markeredgecolor": "white", "clip_on": False, "zorder": 3}
    ranks, ticks = ranking.ranks, ranking.ticks
    for y, rank in enumerate(ranks):
        each = list(rank.each.values())
        ax.plot(rank.span, [y, y], color=_EACH, linewidth=2, zorder=2)
        ax.plot(each, [y] * len(each), "o", color=_EACH, markersize=6, markeredgewidth=1, **ring)
        ax.plot(rank.score, y, "o", color=_MEAN, markersize=9.5, markeredgewidth=1.5, **ring)
        ax.annotate(
            ranking.said(rank.score), (1, y), (16, 0), xycoords=("axes fraction", "data"),
            textcoords="offset points", va="center", fontsize=10, fontweight="bold", color=INK,
        )  # fmt: skip
    style_axes(ax, grid="x")
    ax.set_title(ranking.title, fontsize=10, fontweight="bold", loc="left", color=INK)
    ax.set_yticks(range(len(ranks)), [rank.name for rank in ranks], fontsize=10)
    ax.set_ylim(len(ranks) - 0.4, -0.6)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks], fontsize=9, color=MUTED)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(ranking.axis, fontsize=9, color=MUTED)


def _draw_neighbours(
    ax: Any, bars: Sequence[Bar | None], names: Sequence[str], *, few: bool
) -> None:
    """The bars of one set of features on ``ax``; ``few``: fewer marks on its axis."""
    for y, bar in enumerate(bars):
        if bar is None:
            continue
        ax.barh(y, bar.share, height=0.6, color=bar.colour, alpha=0.8)
        ax.plot([bar.chance] * 2, [y - 0.4, y + 0.4], color=INK, linewidth=2)
        if len(bar.repeats) > 1:
            ax.plot(
                bar.repeats, [y] * len(bar.repeats), "o", color=INK, markersize=3.5, clip_on=False
            )
    style_axes(ax, grid="x")
    ax.tick_params(labelsize=9)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, 1)
    ticks = np.linspace(0, 1, 3 if few else 6)
    ax.set_xticks(ticks, [percent(x) for x in ticks])


def is_written(rows: int, columns: int) -> bool:
    """Whether a heatmap of ``rows`` by ``columns`` holds its numbers and marks."""
    return rows * columns <= _WRITTEN


def _draw_tree(ax: Any, tree: Branches, *, above: bool = False) -> None:
    """The branches of a tree beside the rows of a heatmap, or ``above`` its columns."""
    for branch in tree:
        across, along = branch["h"], branch["p"]
        drawn = (along, across) if above else (across, along)
        colour, width = (_LINK, 1.6) if branch["s"] else (GREY, 1.0)
        ax.plot(*drawn, color=colour, linewidth=width, solid_joinstyle="miter")
    top = max(max(branch["h"]) for branch in tree) * 1.08 or 1.0
    if above:
        ax.set_ylim(0, top)
    else:
        ax.set_xlim(top, 0)
    ax.axis("off")


def _squares(
    ax: Any,
    colours: np.ndarray,
    text: Sequence[Sequence[str]] | None,
    names: tuple[Sequence[str], Sequence[str]],
    font: float = 7,
) -> None:
    """A heatmap of ``colours`` (rows by columns by RGB) with its ``text`` (in ``font`` points) and
    ``names``."""
    ax.imshow(colours, aspect="auto", interpolation="nearest")
    rows, columns = names
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.set_xticks(range(len(columns)), columns, rotation=40, ha="right", fontsize=8)
    ax.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    for i, line in enumerate(() if text is None else text):
        for j, said in enumerate(line):
            if said:
                ink = _ink(tuple(colours[i, j]))
                ax.text(j, i, said, ha="center", va="center", fontsize=font, color=ink)


def similarity_figure(
    names: Sequence[str], panels: Mapping[str, np.ndarray], tree: Branches
) -> Figure:
    """The distance between every two conditions with their tree, its exploratory p and its
    reproducible p (``panels``: ``distance``, ``p`` and ``p_repeats``, NaN where not drawn;
    ``through``: the distances through the control, marked †), the conditions in the order of the
    tree."""
    n = len(names)
    # The width of a journal page where the squares can still be read.
    named = 0.075 * max(map(len, names)) + 0.9
    side = max(1.7, min(max((PAGE - named) / 3, 0.36 * n), 0.42 * n + 0.6))
    figure = Figure(figsize=(3 * side + named, side + named), layout="constrained")
    font = min(7.0, 14 * side / n)  # "≤ 0.001" inside its square
    axes = figure.subplots(1, 4, gridspec_kw={"width_ratios": [0.25, 1, 1, 1]})
    _draw_tree(axes[0], tree)
    axes[0].set_ylim(n - 0.5, -0.5)
    far = panels["distance"]
    most = np.nanmax(far) if np.isfinite(far).any() else 1.0
    titles = {
        "distance": "A  How far apart? (SD)",
        "p": "B  Told apart? (exploratory p)",
        "p_repeats": "C  Reproducible? (p)",
    }
    for ax, (key, title) in zip(axes[1:], titles.items(), strict=True):
        values, colours = panels[key], np.ones((n, n, 3))
        text = [[""] * n for _ in range(n)]
        for i in range(n):
            colours[i, i] = _SAME
            for j in range(i):
                value = float(values[i, j])
                if key == "distance":
                    share = value / most if most and np.isfinite(value) else 1.0
                    colours[i, j] = [a + (b - a) * share for a, b in zip(_NEAR, _FAR, strict=True)]
                    mark = "†" if panels["through"][i, j] else ""
                    text[i][j] = f"{value:.2f}{mark}" if np.isfinite(value) else "–"
                else:
                    colours[i, j] = p_colour(value)
                    text[i][j] = format_p(value) if np.isfinite(value) else "–"
        rows = names if key == "distance" else [""] * n  # the rows are the same in all three
        _squares(ax, colours, text if is_written(n, n) else None, (rows, names), font)
        ax.set_title(title, loc="left", fontsize=9)
    return figure


class Grid(NamedTuple):
    """Every feature against the control: ``d`` and its ``text``, features by conditions."""

    features: Sequence[str]
    conditions: Sequence[str]
    d: np.ndarray
    text: Sequence[Sequence[str]]


def features_figure(
    grid: Grid,
    tree: Branches = (),
    above: Branches = (),
    cuts: Sequence[int] = (),
    *,
    transposed: bool = False,
) -> Figure:
    """Cohen's d of every feature and condition against the control; clustered: with the trees of
    the features (``tree``) and of the conditions (``above``), the control
    in grey, and a line where a group of features ends (``cuts``). ``transposed``: the features are
    the columns."""
    rows, columns = len(grid.features), len(grid.conditions)
    longest = max(map(len, grid.features), default=0)
    beside = 1.0 if len(tree) else 0.01
    over = 0.6 if len(above) else 0.01
    named = 0.075 * longest + beside + 0.4
    wide = max(1.6, min(max(PAGE - named, 0.45 * columns), 0.62 * columns))
    high = max(1.2, min(0.24, max(0.12, 9 / rows)) * rows)
    size = (named + wide, high + over + 1.1)
    figure = Figure(figsize=size, layout="constrained")
    axes = figure.subplots(
        2, 2, gridspec_kw={"width_ratios": [beside, wide], "height_ratios": [over, high]}
    )
    for ax in axes[0]:
        ax.axis("off")
    axes[1, 0].axis("off")
    if len(tree):
        _draw_tree(axes[1, 0], tree)
        axes[1, 0].set_ylim(rows - 0.5, -0.5)
    if len(above):
        _draw_tree(axes[0, 1], above, above=True)
        axes[0, 1].set_xlim(-0.5, columns - 0.5)
    main = axes[1, 1]
    colours = np.array([[d_colour(float(d)) for d in line] for line in grid.d])
    empty = [j for j in range(columns) if not any(line[j] for line in grid.text)]
    colours[:, empty] = _SAME  # the control's column
    own = [i for i in range(rows) if not any(grid.text[i])]
    colours[own] = _SAME  # or its row, with the conditions as rows
    written = grid.text if is_written(rows - len(own), columns - len(empty)) else None
    _squares(main, colours, written, (grid.features, grid.conditions))
    for cut in cuts:
        (main.axvline if transposed else main.axhline)(cut - 0.5, color=INK, linewidth=1)
    return figure


def moves_figure(
    curves: Sequence[tuple[str, pd.DataFrame]],
    have: float,
    top: float,
    labels: tuple[str, Callable[[float], str]],
) -> Figure:
    """How much each result moves with the number of fields: a panel for each of ``curves`` (its
    name; a line for each result, the fields as index), with the fields imaged (``have``), up to
    ``top``; ``labels``: the words under the axis, and how a movement is written."""
    across = min(3, len(curves))
    down = -(-len(curves) // across)
    figure = Figure(
        figsize=(2.2 * across + 0.4 + 0.6 * (across < 2), 2.2 * down), layout="constrained"
    )
    axes = np.atleast_1d(figure.subplots(down, across, sharey=True)).ravel()
    for ax in axes[len(curves) :]:
        ax.axis("off")
    for ax, (name, lines) in zip(axes, curves, strict=False):
        fields = lines.index.to_numpy(dtype=float)
        ax.plot(fields, lines.clip(upper=top), color="#6b6b6b", linewidth=0.7, alpha=0.5)
        if lines.shape[1] > 1:
            ax.plot(fields, lines.median(axis=1).clip(upper=top), color=_LINK, linewidth=2)
        ax.axhline(1.0, color=_LIMIT, linewidth=1.2)
        ax.axvline(have, color=INK, linewidth=1, linestyle="--")
        style_axes(ax, grid="")
        ax.tick_params(labelsize=8)
        ax.set_ylim(0, top)
        ax.yaxis.set_major_formatter(lambda value, _: labels[1](value))
        ax.set_title(name, loc="left", fontsize=10)
    figure.supxlabel(labels[0], fontsize=9)
    figure.supylabel("expected change (% of the limit)", fontsize=9)
    return figure


__all__ = [
    "Bar",
    "Grid",
    "features_figure",
    "is_written",
    "moves_figure",
    "neighbours_figure",
    "similarity_figure",
]
