"""The words of a ``plots.plots_of_data`` figure (private): its title, which says what is
plotted, what a point is and what its lines are, its legend of technical repeats, the name of
its value axis and the n under each condition; and the conditions and repeats imaged without
any observation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes

from ._identity import identity_key, row_keys
from ._palette import MUTED
from ._plain_words import plain
from ._repeat_groups import REPEAT_LEVEL_COLUMNS
from ._report_text import section
from ._wording import count, fields, listing, ordinal
from .metadata import TECHNICAL_REPEAT_COLUMN
from .schema import fov_positions, observation_words

TEXT = section("plots").split


def legend(ax: Axes, layout: Any, shapes: Sequence[str], n_technical: int) -> None:
    """The technical repeats' shapes, by rank, beside the plot; nothing when every biological
    repeat has one, and a note when there are more than shapes."""
    if layout.technical_col is None or n_technical < 2:
        return
    if n_technical <= len(shapes):
        handles = [
            ax.scatter(
                [],
                [],
                color=MUTED,
                marker=shapes[rank],
                s=30,
                label=f"{ordinal(rank + 1)}",
            )
            for rank in range(n_technical)
        ]
        ax.legend(
            handles=handles,
            frameon=False,
            fontsize=9.5,
            title=(
                f"{_named('well', layout.technical_col, (TECHNICAL_REPEAT_COLUMN,))}"
                ",\nin order within each\nbiological repeat"
            ),
            title_fontsize=9.5,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            alignment="left",
        )
    else:
        ax.text(
            0.01,
            0.99,
            TEXT["technical"].format(
                n_technical=n_technical,
                wells=_named("wells", layout.technical_col, (TECHNICAL_REPEAT_COLUMN,)),
                shapes=len(shapes),
            ),
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color=MUTED,
        )


def _named(word: str, column: str | None, standard: Sequence[str]) -> str:
    """``word``, with its column in brackets when the column has another name than the
    MorphoBricks ones, ``standard`` (``technical repeat (well)``)."""
    if column is None or column in standard or str(column).lower() in (word, word.rstrip("s")):
        return word
    return f"{word} ({column})"


def _pooled_name(layout: Any) -> str:
    """The pooled top-level units in words: ``biological repeats`` or their columns."""
    if len(layout.pooled_cols) == 1 and layout.pooled_cols[0] in (
        layout.repeat_col,
        *REPEAT_LEVEL_COLUMNS,
    ):
        return _named("biological repeats", layout.pooled_cols[0], REPEAT_LEVEL_COLUMNS)
    return f"units of {'/'.join(layout.pooled_cols)}"


def title(
    feature: str,
    part: str,
    layout: Any,
    words: tuple[str, str],
    units: str | None = None,
    spread: bool = True,
) -> str:
    """What is plotted and how it is split, what a point is, and what the median and the line
    through it are: the spread of the observations (``words``, one and several), never how sure
    the median is (owner, 25 December 2026). ``units``: the rows' plural name when each row is
    its own sampling unit (``_plain_words``), so no field is named. Without ``spread`` (one
    value per condition and repeat side by side) there is no median to explain.
    """
    # A technical repeat is a well, dish or coverslip: "well" in lab words (owner, 2026-10-01).
    technical_word = _named("well", layout.technical_col, (TECHNICAL_REPEAT_COLUMN,))
    repeats = plain(_split_phrase(layout), units)
    coloured = ""
    if layout.technical_col:
        coloured = f", its shape the {technical_word}"
    point = TEXT["point"].format(word=words[0], coloured=coloured)
    head = f"{feature}{part}{repeats}\n{point}"
    if not spread:
        return head
    across = units is None or layout.repeat_col
    means = TEXT["repeat means"] if across else "the tests use means"
    return f"{head}\n{TEXT['median'].format(words=words[1])}\n{means}"


# The units a feature output writes that an axis names, as a figure writes them; "intensity"
# and "dimensionless" say nothing the feature's name does not.
_AXIS_UNITS = {"um": "µm", "um^2": "µm²", "um^3": "µm³", "px": "pixels", "px^2": "pixels²"}


def axis_name(feature: str, note: str | None, unit: str | None) -> str:
    """The value axis's name: the feature with the ``note`` on its values (normalised: no
    unit is left), else with its ``unit`` where the table names one, the feature then in words
    (``Nuclei__area`` in ``um^2``: ``Nuclei area (µm²)``), else the feature's own name."""
    if note is not None:
        return f"{feature} ({note})"
    if unit not in _AXIS_UNITS:
        return feature
    return f"{' '.join(feature.replace('_', ' ').split())} ({_AXIS_UNITS[unit]})"


def in_lines(name: str, most: int = 28) -> str:
    """A long axis name on lines of ``most`` characters, cut after its words (``_``, space);
    words in brackets stay together."""
    lines = [""]
    for word in re.findall(r"\([^)]*\)|[^_ ]*[_ ]*", name):
        if lines[-1] and len(lines[-1] + word.rstrip()) > most:
            lines.append("")
        lines[-1] += word
    return "\n".join(line.rstrip(" ") for line in lines)


def condition_counts(plot: Any, condition: Any, values: np.ndarray) -> list[str]:
    """The n under a condition's name: the observations drawn, the fields imaged and the
    biological repeats. Without fields where each holds one observation (a second count of
    the same), and CellPatcher's "single" is no repeat."""
    layout = plot.layout
    masks = [
        np.ones(len(table), dtype=bool)
        if layout.condition_col is None or condition is None
        else table[layout.condition_col].to_numpy() == condition
        for table in (plot.observed, plot.meta)
    ]
    one, several = observation_words(plot.data)
    drawn = [count(int((masks[0] & ~np.isnan(values)).sum()), one, several)]
    # A repeat whose values are all missing (no control to divide by) is not drawn, nor counted.
    if layout.repeat_col is not None:
        names = [table[layout.repeat_col].astype(str) for table in (plot.observed, plot.meta)]
        held = names[0][masks[0]]
        empty = set(held) - set(held[~np.isnan(values[masks[0]])])
        masks[1] = masks[1] & ~names[1].isin(empty).to_numpy()
    placed = fov_positions(plot.data, plot.data.fovs)
    if one != "field" and len(np.unique(placed)) < len(placed):
        drawn.append(fields(int(masks[1].sum())))
    if layout.repeat_col is not None:
        repeats = set(plot.meta.loc[masks[1], layout.repeat_col].astype(str)) - {"single"}
        drawn += [count(len(repeats), "repeat")] if repeats else []
    return drawn


def _split_phrase(layout: Any) -> str:
    """How the plot is split: biological repeats pooled or side by side, and the units
    pooled within each cluster."""
    repeats_word = _named("biological repeat", layout.repeat_col, REPEAT_LEVEL_COLUMNS)
    repeats = ""
    if layout.pooled_repeats:
        repeats = TEXT["pooled"].format(pooled=_pooled_name(layout), most=layout.max_repeats)
    elif layout.repeat_col and len(layout.repeats) > 1:
        repeats = f"; each {repeats_word} side by side"
    unshown = [
        c for c in layout.pooled_cols if not (layout.pooled_repeats and c == layout.repeat_col)
    ]
    if unshown:
        repeats += TEXT["not apart"].format(unshown="/".join(unshown))
    return repeats


def without_objects(plot: Any, chunk: Sequence[Any]) -> str:
    """The clusters that were imaged but hold no observation, and so have nothing to draw,
    named with their fields: an empty condition is a finding, not a missing one (#200)."""
    layout, meta, observed = plot.layout, plot.meta, plot.observed
    columns = [c for c in (layout.condition_col, layout.repeat_col) if c is not None]
    if not columns or len(observed) == len(meta) == 0:
        return ""
    held = set(row_keys(observed, columns))
    drawn = set(row_keys(observed, columns[:1]))
    last = plot.layout.conditions[-1] in chunk  # an empty condition is said once, at the end
    empty: dict[Any, int] = {}
    shown = {identity_key(c) for c in chunk} if layout.condition_col is not None else set()
    for key in row_keys(meta, columns):
        mine = layout.condition_col is None or key[0] in shown
        if key not in held and (mine or (last and key[:1] not in drawn)):
            empty[key] = empty.get(key, 0) + 1
    if not empty:
        return ""
    word = observation_words(plot.data)[1]
    names = [
        f"{' '.join(text for text, _ in key)} ({fields(number)})" for key, number in empty.items()
    ]
    return f"\nimaged, but without {word}: {listing(names, 6)}"
