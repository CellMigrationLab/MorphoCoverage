"""The clusters of a ``plots.plots_of_data`` figure (private): one cluster drawn (its
points by technical repeat, its median and quartiles), and the most technical repeats a
biological repeat holds.

``layout`` is the figure's ``plots._Layout``. Shared-private: ``_mask``, ``_draw_cluster``
and ``_most_technical``, used by ``plots``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from ._identity import identity_key
from ._palette import INK, MARKERS, OTHER_MARKER


def _mask(table: pd.DataFrame, column: str | None, value: Any) -> np.ndarray:
    """The rows holding ``value`` in ``column``; every row when either is absent."""
    if column is None or value is None:
        return np.ones(len(table), dtype=bool)
    return table[column].to_numpy() == value


def _unit_keys(frame: pd.DataFrame, mask: np.ndarray, layout: Any) -> list[tuple[Any, Any]]:
    """Each ``(top-level unit, technical repeat)`` of the rows of ``frame`` in ``mask``, in
    the canonical order of their labels, whatever the row order.

    The top-level unit is the tuple of the layout's pooled columns (empty
    when nothing is pooled), so a technical repeat is identified within it:
    well ``B02`` of two pooled repeats is two technical repeats.
    """
    rows = frame.loc[mask]
    tops = list(zip(*(rows[c] for c in layout.pooled_cols), strict=True))
    tops = tops if layout.pooled_cols else [()] * len(rows)
    technical = rows[layout.technical_col] if layout.technical_col else [None] * len(rows)
    units = dict.fromkeys(zip(tops, technical, strict=True))
    return sorted(units, key=lambda u: ([identity_key(v) for v in u[0]], identity_key(u[1])))


def _unit_mask(frame: pd.DataFrame, layout: Any, top: tuple, replicate: Any) -> np.ndarray:
    """The rows of ``frame`` in one ``(top-level unit, technical repeat)``."""
    mask = _mask(frame, layout.technical_col, replicate)
    for column, value in zip(layout.pooled_cols, top, strict=True):
        mask &= frame[column].to_numpy() == value
    return mask


def _draw_cluster(
    ax: Axes,
    slot: tuple[float, float],
    rows: np.ndarray,
    values: np.ndarray,
    observed: pd.DataFrame,
    layout: Any,
    colour: str,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """One cluster (a condition and biological repeat) at ``slot`` (its x and width): its points
    in the condition's ``colour``, each technical repeat by shape, then its median (a thick
    line) and the range that holds the middle half of its points (a thin line, without the caps
    of an interval). Returns the quartiles: the lower, the median, the upper.

    ``rows`` is the boolean mask of the cluster's observations, ``observed`` every
    observation's metadata (its field's)."""
    x, width = slot
    half = 0.4 * width
    ranks: dict[tuple, int] = {}
    # The technical repeats in a row that share a shape are drawn at once, in their order.
    points: list[tuple[str, list[np.ndarray]]] = []
    for top, replicate in _unit_keys(observed, rows, layout):
        # Shapes by rank within the top-level unit (the biological repeat), as the legend says.
        rank = ranks.get(top, 0)
        ranks[top] = rank + 1
        y = values[rows & _unit_mask(observed, layout, top, replicate)]
        y = y[~np.isnan(y)]
        if not len(y):
            continue
        marker = MARKERS[rank] if rank < len(MARKERS) else OTHER_MARKER
        if not points or points[-1][0] != marker:
            points.append((marker, []))
        points[-1][1].append(y)
    for marker, held in points:
        y = np.concatenate(held)
        ax.scatter(
            x + rng.uniform(-half, half, size=len(y)),
            y,
            s=16,
            alpha=0.5,
            color=colour,
            marker=marker,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
    drawn = values[rows]
    drawn = drawn[~np.isnan(drawn)]
    if not len(drawn):
        return np.nan, np.nan, np.nan
    low, median, high = (float(q) for q in np.percentile(drawn, [25, 50, 75]))
    if len(drawn) == 1:  # one value: the point says it all, a line would cover it
        return low, median, high
    ax.vlines(x, low, high, color=INK, lw=1.8, zorder=3)
    ax.hlines(median, x - 0.34 * width, x + 0.34 * width, color=INK, lw=3, zorder=4)
    return low, median, high


def _most_technical(observed: pd.DataFrame, layout: Any) -> int:
    """The most technical repeats with observations one biological repeat of a cluster holds."""
    if layout.technical_col is None or not len(observed):
        return 0
    shown = [layout.condition_col] + ([] if layout.pooled_repeats else [layout.repeat_col])
    top = [*(c for c in shown if c is not None), *layout.pooled_cols]
    if not top:
        return int(observed[layout.technical_col].nunique())
    return int(observed.groupby(top, sort=False)[layout.technical_col].nunique().max())
