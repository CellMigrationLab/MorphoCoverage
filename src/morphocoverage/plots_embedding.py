"""Figures of an ``embedding.Embedding``: the PCA biplot and the UMAP, coloured by condition,
or by group (``groups``).

- **PCA**: every observation a point on the first two axes (each labelled with its share of
  the variance), coloured by condition (the control in the first colour, not grey, and drawn
  first so the conditions sit on top; past 12 conditions only the control and the
  ``highlight`` conditions keep a colour, ``_palette.condition_palette``, the others grey
  under them, one entry in the legend), and an arrow per highlighted feature: its loadings on
  the two axes, scaled to the cloud, so the direction a feature pulls the observations is
  read off the figure. The highlighted features are the discovery's best-ranked
  (``Embedding.loadings["top"]``), or the ``ARROWS`` features with the largest loadings when
  none is ranked.
- **UMAP**: the observations UMAP placed, coloured the same way; its axes have no units.

Figures are ``matplotlib.figure.Figure`` objects built without pyplot, as in ``plots``.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from ._palette import COLOURS, FONT, GREY, INK, condition_palette, style_axes
from ._plots_text import in_lines
from ._wording import count, percent
from .embedding import Embedding
from .metadata import CONDITION_COLUMN, sorted_labels
from .schema import observation_words

if TYPE_CHECKING:
    from matplotlib.axes import Axes

ARROWS = 5
GROUP_COLUMN = "group"


def _colours(points: pd.DataFrame, control: Any, highlight: Sequence[Any]) -> dict[Any, str]:
    """A colour per condition in sorted order, the control first in the palette's first
    colour (a grey control is hard to see); past 12, grey but for the control and the
    ``highlight`` conditions (``_palette.condition_palette``)."""
    if CONDITION_COLUMN not in points:
        return {None: COLOURS[0]}
    conditions = sorted_labels(points[CONDITION_COLUMN], control)
    return condition_palette(conditions, control, highlight)


def _grouped(points: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """``points`` with the group of each observation (missing: in none), read by its index."""
    observations = points["observation"]
    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series, such as find_populations(...).labels")
    if not (observations.is_unique and groups.index.is_unique):
        raise ValueError("groups needs an observation table whose row labels do not repeat")
    if len(absent := observations[~observations.isin(groups.index)]):
        raise ValueError(f"groups lacks {count(len(absent), 'observation')} of the embedding")
    return points.assign(**{GROUP_COLUMN: groups.reindex(observations).to_numpy(dtype=object)})


def _group_colours(points: pd.DataFrame) -> tuple[dict[Any, str], str]:
    """A colour per group, the largest first, and the legend's words for the grey ones: the
    observations in no group, and the groups past the palette's colours."""
    sizes = points[GROUP_COLUMN].value_counts()
    names = sorted(sizes.index, key=lambda name: (-sizes[name], str(name)))
    colours = dict(zip(names, COLOURS, strict=False))
    more = len(names) - len(colours)
    return colours, f"in no group or in {count(more, 'smaller group')}" if more else "in no group"


def _scatter(
    ax: Axes,
    points: pd.DataFrame,
    x: str,
    y: str,
    colours: dict[Any, str],
    by: str = CONDITION_COLUMN,
    rest: str | None = None,
) -> None:
    """The points by condition, or by the column ``by``: the grey ones first, as one entry of
    the legend. With ``rest``, its words, the grey ones are those without a colour."""
    greyed = [c for c, colour in colours.items() if colour == GREY]
    grey = points.iloc[:0]
    if rest is not None:
        grey = points[~points[by].isin(list(colours))]
    elif greyed:
        grey = points[points[by].isin(greyed)]
    if len(grey):
        mine = grey.dropna(subset=[x, y])
        ax.scatter(
            mine[x],
            mine[y],
            s=6,
            alpha=0.45,
            color=GREY,
            linewidths=0,
            label=f"{rest or f'the other {len(greyed)} conditions'} ({len(mine)})",
            rasterized=True,
        )
    coloured = {c: colour for c, colour in colours.items() if colour != GREY}
    for condition, colour in coloured.items():
        mine = points if condition is None else points[points[by] == condition]
        mine = mine.dropna(subset=[x, y])
        ax.scatter(
            mine[x],
            mine[y],
            s=8,
            alpha=0.6,
            color=colour,
            linewidths=0,
            label=f"{condition} ({len(mine)})" if condition is not None else None,
            rasterized=True,
        )
    if any(c is not None for c in colours):
        longest = max(len(f"{c} ({len(points)})") for c in coloured)
        ax.legend(
            frameon=False,
            fontsize=FONT - 2,
            markerscale=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=min(len(coloured) + bool(len(grey)), 4, max(1, int(62 / (longest + 9)))),
        )


def _spread_labels(
    positions: list[tuple[float, float]], x_span: float, y_span: float, lines: int = 1
) -> list[tuple[float, float]]:
    """Label positions, in the order of ``positions``, with labels that fall on one another
    moved apart vertically: arrows of duplicated or collinear features end at nearly one point
    (audit A7). Placed from the lowest up, then returned in the given order, so each label
    stays its own arrow's (#557); ``lines``: of the highest label."""
    gap = lines * 0.05 * y_span
    placed: list[tuple[float, float]] = []
    spots: list[tuple[float, float]] = list(positions)
    for i in sorted(range(len(positions)), key=lambda i: positions[i][1]):
        x, y = positions[i]
        while any(abs(y - py) < gap and abs(x - px) < 0.3 * x_span for px, py in placed):
            y += gap
        placed.append((x, y))
        spots[i] = (x, y)
    return spots


def _frame(ax: Axes, points: pd.DataFrame, x: str, y: str) -> int:
    """The part shown, as on the report page: the middle 99% of the points on each axis (all, with
    fewer than 200) and some room, so a few far points never squeeze the others; how many lie
    outside."""
    drawn = points[[x, y]].dropna()
    cut = 0.0 if len(drawn) < 200 else 0.005
    low, high = drawn.quantile(cut), drawn.quantile(1 - cut)
    room = 0.15 * (high - low).where(high > low, 1.0)
    low, high = low - room, high + room
    ax.set_xlim(low[x], high[x])
    ax.set_ylim(low[y], high[y])
    return int(((drawn < low) | (drawn > high)).any(axis=1).sum())


def _outside(n: int, unit: str) -> str:
    return f"; {count(n, unit)} outside the view" if n else ""


def _reach(shown: pd.DataFrame, x: tuple[float, float], y: tuple[float, float]) -> float:
    """How much longer every arrow is drawn: all keep their directions and relative lengths, and
    end inside the frame ``x`` by ``y``."""
    ends = [
        0.8 * (high if value > 0 else low) / value
        for values, (low, high) in ((shown["pc1"], x), (shown["pc2"], y))
        for value in map(float, values)
        if value
    ]
    return min((end for end in ends if end > 0), default=1.0)


def _arrows(ax: Axes, embedding: Embedding) -> None:
    loadings = embedding.loadings
    shown = loadings[loadings["top"]]
    if shown.empty:
        size = np.hypot(loadings["pc1"], loadings["pc2"])
        shown = loadings.loc[size.sort_values(ascending=False).index[:ARROWS]]
    x_low, x_high = ax.get_xlim()
    y_low, y_high = ax.get_ylim()
    reach = _reach(shown, (x_low, x_high), (y_low, y_high))
    tips = [(float(r.pc1) * reach, float(r.pc2) * reach) for r in shown.itertuples()]
    labels = [in_lines(str(name), 24) for name in shown["feature"]]
    spots = _spread_labels(
        [(dx * 1.06, dy * 1.06) for dx, dy in tips],
        x_high - x_low,
        y_high - y_low,
        max(name.count("\n") + 1 for name in labels),
    )
    for name, (dx, dy), (lx, ly) in zip(labels, tips, spots, strict=True):
        ax.annotate(
            "",
            xy=(dx, dy),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.6},
        )
        label = ax.text(
            lx,
            ly,
            name,
            fontsize=FONT - 2.5,
            weight="bold",
            color=INK,
            ha="left" if dx >= 0 else "right",
            va="center",
            in_layout=False,  # the axes hold it: the panel keeps its width
        )
        label.set_path_effects([withStroke(linewidth=3, foreground="white")])
    # Keep every arrow and label inside the axes: they must not run into the title.
    x_pad, y_pad = 0.04 * (x_high - x_low), 0.06 * (y_high - y_low)
    longest = max(len(line) for name in labels for line in name.split("\n"))
    x_room = 0.022 * longest * (x_high - x_low)
    lows = [
        min(
            x_low,
            *(
                x - (x_room if dx < 0 else 0) - x_pad
                for (x, _), (dx, _) in zip(spots, tips, strict=True)
            ),
        )
    ]
    highs = [
        max(
            x_high,
            *(
                x + (x_room if dx >= 0 else 0) + x_pad
                for (x, _), (dx, _) in zip(spots, tips, strict=True)
            ),
        )
    ]
    ax.set_xlim(lows[0], highs[0])
    ax.set_ylim(
        min(y_low, *(y - y_pad for _, y in spots)), max(y_high, *(y + y_pad for _, y in spots))
    )


SIZE = (5.4, 4.8)  # inches: a map takes most of a page's width in a paper


def _small(ax: Any) -> None:
    """The words of the axes in the size that the map leaves for them."""
    ax.tick_params(labelsize=FONT - 3)
    ax.xaxis.label.set_size(FONT - 2)
    ax.yaxis.label.set_size(FONT - 2)


def _wrapped(title: str) -> str:
    return "\n".join(textwrap.wrap(title, 72))


def embedding_figures(
    embedding: Embedding,
    *,
    control: Mapping[str, Any] | None = None,
    highlight: Sequence[Any] = (),
    groups: pd.Series | None = None,
) -> dict[str, Figure]:
    """``{"pca": Figure, "umap": Figure}`` (UMAP only when it was computed; see the module).
    ``control`` (``{"condition": ...}``) is drawn first, in the first colour; past 12
    conditions, the ``highlight`` conditions are the others in colour. ``groups`` (the ``labels``
    of ``find_populations`` or ``population_shares`` on the same observations) colours the points
    by group in place of the condition, the largest first, those in no group grey."""
    if not isinstance(embedding, Embedding):
        raise TypeError("embedding must be an embedding.Embedding")
    points, by, rest = embedding.points, CONDITION_COLUMN, None
    if groups is None:
        control_value = dict(control or {}).get(CONDITION_COLUMN)
        colours = _colours(points, control_value, highlight)
    else:
        points, by = _grouped(points, groups), GROUP_COLUMN
        colours, rest = _group_colours(points)
    unit = observation_words(embedding.settings)[0]
    n_features = len(embedding.settings["features"])
    figures: dict[str, Figure] = {}
    figure = Figure(figsize=SIZE, layout="constrained")
    ax = figure.add_subplot()
    _scatter(ax, points, "pc1", "pc2", colours, by, rest)
    style_axes(ax, grid="both")
    _small(ax)
    outside = _frame(ax, points, "pc1", "pc2")
    _arrows(ax, embedding)
    first, second = embedding.explained
    ax.set_xlabel(f"PC1 ({percent(first)} of the variance)")
    ax.set_ylabel(f"PC2 ({percent(second)} of the variance)")
    ax.set_title(
        _wrapped(
            f"PCA of {count(n_features, 'feature')}, standardised; "
            f"{count(len(points), unit)}{_outside(outside, unit)}; arrows: the features' loadings"
        ),
        fontsize=8.5,
        loc="left",
    )
    figures["pca"] = figure
    if points["umap1"].notna().any():
        figure = Figure(figsize=SIZE, layout="constrained")
        ax = figure.add_subplot()
        _scatter(ax, points, "umap1", "umap2", colours, by, rest)
        style_axes(ax, grid="")
        _small(ax)
        outside = _frame(ax, points, "umap1", "umap2")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        settings = embedding.settings
        ax.set_title(
            _wrapped(
                f"UMAP of {count(n_features, 'feature')}, standardised; "
                f"{count(settings['umap_points'], unit)} (n_neighbors {settings['n_neighbors']}, "
                f"min_dist {settings['min_dist']:g}){_outside(outside, unit)}"
            ),
            fontsize=8.5,
            loc="left",
        )
        figures["umap"] = figure
    return figures


__all__ = ["embedding_figures"]
