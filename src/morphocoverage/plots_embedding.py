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
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from ._palette import COLOURS, FONT, GREY, INK, condition_palette, style_axes
from ._plots_text import in_lines
from ._style import condition_name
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
            label=f"{rest or f'the other {len(greyed)} conditions'} ({len(mine):,})",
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
            label=f"{condition_name(condition)} ({len(mine):,})" if condition is not None else None,
            rasterized=True,
        )
    if any(c is not None for c in colours):
        longest = max(len(f"{c} ({len(points):,})") for c in coloured)
        ax.legend(
            frameon=False,
            fontsize=FONT - 2,
            markerscale=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=min(len(coloured) + bool(len(grey)), 4, max(1, int(62 / (longest + 9)))),
        )


def _spread_labels(
    boxes: Sequence[tuple[float, float, float, float]],
) -> list[tuple[float, float]]:
    """The place of each label of ``boxes`` (its x, its y at the middle, its width, negative to the
    left, and its height), in their order. Labels that fall on one another stand in one column
    beside their arrows, in the order of the arrows' ends (audit A7, #557): arrows of duplicated
    or collinear features end at nearly one point."""
    spots, moved = [(x, y) for x, y, _, _ in boxes], set()

    def meet(i: int, j: int) -> bool:
        (a, up, wide, tall), (b, other, broad, high) = ((*spots[k], *boxes[k][2:]) for k in (i, j))
        beside = max(a, a + wide) <= min(b, b + broad) or max(b, b + broad) <= min(a, a + wide)
        return not beside and abs(up - other) < (tall + high) / 2 * (1 - 1e-9)

    while clash := {k for pair in combinations(range(len(boxes)), 2) if meet(*pair) for k in pair}:
        if clash <= moved:
            break
        moved |= clash
        for side in (1, -1):
            mine = sorted((i for i in moved if boxes[i][2] * side > 0), key=lambda i: boxes[i][1])
            heights: list[float] = []
            for before, i in zip([None, *mine], mine, strict=False):
                least = -np.inf if before is None else (boxes[before][3] + boxes[i][3]) / 2
                heights.append(max(boxes[i][1], heights[-1] + least if heights else least))
            for i, y in zip(mine, heights, strict=True):
                x = side * max(side * boxes[k][0] for k in mine)
                away = np.mean([h - boxes[k][1] for k, h in zip(mine, heights, strict=True)])
                spots[i] = (x, float(y - away))
    return spots


def _frame(ax: Axes, points: pd.DataFrame, x: str, y: str) -> None:
    """The part shown, as on the report page: the middle 99% of the points on each axis (all, with
    fewer than 200) and some room, so a few far points never squeeze the others."""
    drawn = points[[x, y]].dropna()
    cut = 0.0 if len(drawn) < 200 else 0.005
    low, high = drawn.quantile(cut), drawn.quantile(1 - cut)
    room = 0.15 * (high - low).where(high > low, 1.0)
    low, high = low - room, high + room
    ax.set_xlim(low[x], high[x])
    ax.set_ylim(low[y], high[y])


def _beyond(figure: Figure, points: pd.DataFrame, x: str, y: str, unit: str) -> str:
    """How many points lie outside the view (kept as ``figure.outside``), for its title."""
    ax, drawn = figure.axes[0], points[[x, y]].dropna().to_numpy()
    low, high = np.array([ax.get_xlim(), ax.get_ylim()]).T
    n = figure.outside = int(((drawn < low) | (drawn > high)).any(axis=1).sum())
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


# The share of the axes that a character of a label takes across, and a line of it up.
_CHARACTER, _LINE = 0.0175, 0.048


def _with_room(
    limits: tuple[float, float], ends: Sequence[tuple[float, float]]
) -> tuple[float, float]:
    """The ``limits`` of an axis, widened where a label of ``ends`` (where it starts, and the share
    of the axis it takes, negative to the left or down) would run out of it."""
    low, high = limits
    for _ in range(2):  # widening one side makes the labels of the other longer
        high = max([high, *((at - part * low) / (1 - part) for at, part in ends if part > 0)])
        low = min([low, *((at + part * high) / (1 + part) for at, part in ends if part < 0)])
    return low, high


def _arrows(ax: Axes, embedding: Embedding) -> None:
    """The arrows of the best-ranked features (or of the largest loadings), each with its name at
    its tip, or joined to it by a thin line where names would fall on one another."""
    loadings = embedding.loadings
    shown = loadings[loadings["top"]]
    if shown.empty:
        size = np.hypot(loadings["pc1"], loadings["pc2"])
        shown = loadings.loc[size.sort_values(ascending=False).index[:ARROWS]]
    across, up = ax.get_xlim(), ax.get_ylim()
    reach = _reach(shown, across, up)
    tips = [(float(r.pc1) * reach, float(r.pc2) * reach) for r in shown.itertuples()]
    labels = [in_lines(str(name), 24) for name in shown["feature"]]
    wide = [_CHARACTER * max(map(len, name.split("\n"))) for name in labels]
    wide = [part if dx >= 0 else -part for part, (dx, _) in zip(wide, tips, strict=True)]
    tall = [_LINE * (name.count("\n") + 1) for name in labels]
    at = [(dx * 1.06, dy * 1.06) for dx, dy in tips]
    room = [(x, part + np.sign(part) * 0.03) for (x, _), part in zip(at, wide, strict=True)]
    across = _with_room(across, room)
    span, spots = across[1] - across[0], at
    for _ in range(3):  # the axis grows for the names moved, and their height with it
        high = up[1] - up[0]
        sizes = [(part * span, lines * high) for part, lines in zip(wide, tall, strict=True)]
        spots = _spread_labels([(*spot, *size) for spot, size in zip(at, sizes, strict=True)])
        ends = [
            (y, side * (lines / 2 + 0.03))
            for (_, y), lines in zip(spots, tall, strict=True)
            for side in (1, -1)
        ]
        up = _with_room(up, ends)
    ax.set_xlim(across)
    ax.set_ylim(up)
    for name, (dx, dy), (lx, ly), start in zip(labels, tips, spots, at, strict=True):
        ax.annotate(
            "",
            xy=(dx, dy),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.6},
        )
        if (lx, ly) != start:
            ax.plot([dx, lx], [dy, ly], color=INK, linewidth=0.7)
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
    _frame(ax, points, "pc1", "pc2")
    _arrows(ax, embedding)
    outside, figure.colours = _beyond(figure, points, "pc1", "pc2", unit), colours
    first, second = embedding.explained
    ax.set_xlabel(f"PC1 ({percent(first)} of the variance)")
    ax.set_ylabel(f"PC2 ({percent(second)} of the variance)")
    ax.set_title(
        _wrapped(
            f"PCA of {count(n_features, 'feature')}, standardised; "
            f"{count(len(points), unit)}{outside}; arrows: the features' loadings"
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
        _frame(ax, points, "umap1", "umap2")
        outside, figure.colours = _beyond(figure, points, "umap1", "umap2", unit), colours
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        settings = embedding.settings
        ax.set_title(
            _wrapped(
                f"UMAP of {count(n_features, 'feature')}, standardised; "
                f"{count(settings['umap_points'], unit)} (n_neighbors {settings['n_neighbors']}, "
                f"min_dist {settings['min_dist']:g}){outside}"
            ),
            fontsize=8.5,
            loc="left",
        )
        figures["umap"] = figure
    return figures


__all__ = ["embedding_figures"]
