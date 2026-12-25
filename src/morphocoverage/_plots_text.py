"""The words of a ``plots.plots_of_data`` figure (private): its title, which says what is
plotted, what a point is and what the interval resamples, and its legend of technical
repeats; and the conditions and repeats imaged without any observation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from matplotlib.axes import Axes

from ._identity import identity_key, row_keys
from ._palette import MUTED
from ._plain_words import plain
from ._repeat_groups import REPEAT_LEVEL_COLUMNS
from ._wording import fields, listing, ordinal, rate
from .metadata import TECHNICAL_REPEAT_COLUMN
from .schema import observation_words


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
            f"up to {n_technical} "
            f"{_named('wells', layout.technical_col, (TECHNICAL_REPEAT_COLUMN,))} per "
            f"biological repeat: the first {len(shapes)} shaped in order, the others small dots",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color=MUTED,
        )


def _span(counts: Sequence[int]) -> str:
    """``3`` or ``2 to 5``."""
    return f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"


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
    unit: str,
    summary: str,
    level: float,
    clusters: Sequence[tuple[int, list[int]]] = (),
    units: str | None = None,
    single: bool = False,
) -> str:
    """Three lines: what is plotted and how it is split, what a point is, what the interval is.

    ``clusters`` holds, per cluster, its top-level units and each one's
    technical repeats (``_cluster_units``): the interval line says how many
    units are resampled, and a fourth line warns when a cluster has only 2 or
    3, which no resampling turns into a reliable interval, or a single
    technical repeat, whose interval resamples its fields and so shows
    field-to-field variation only (it covered the repeat's median about half
    the time with a well SD above the field SD). ``units``: the rows' plural name when each
    row is its own sampling unit (``_plain_words``), so no field is named. ``single``: one
    value per condition and repeat, so repeats side by side have no interval to describe.
    """
    # A technical repeat is a well, dish or coverslip: "well" in lab words (owner, 2026-10-01).
    technical_word = _named("well", layout.technical_col, (TECHNICAL_REPEAT_COLUMN,))
    # A cluster is the points of one condition, or of one condition in one repeat.
    cluster = "condition" if layout.pooled_repeats or not layout.repeat_col else "repeat"
    repeats = plain(_split_phrase(layout), units)
    coloured = ""
    if layout.technical_col:
        coloured = f", its shape the {technical_word}"
    head = f"{feature}{part}{repeats}\nevery {unit} a point in its condition's colour{coloured}"
    if single and not layout.pooled_repeats:
        return head
    resampled, caveat = (plain(t, units) for t in _resampled(layout, cluster, clusters))
    if summary == "median":
        across = units is None or layout.repeat_col
        means = "the tests across repeats use the repeat means" if across else "the tests use means"
        caveat += f"\nthe median is drawn; {means}"
    return f"{head}\n{summary} with its {rate(level)} interval from resampling {resampled}{caveat}"


def _split_phrase(layout: Any) -> str:
    """How the plot is split: biological repeats pooled or side by side, and the units
    pooled within each cluster."""
    repeats_word = _named("biological repeat", layout.repeat_col, REPEAT_LEVEL_COLUMNS)
    repeats = ""
    if layout.pooled_repeats:
        repeats = (
            f"; each condition's {_pooled_name(layout)} pooled (more than the {layout.max_repeats} "
            "that can be shown side by side)"
        )
    elif layout.repeat_col:
        repeats = f"; each {repeats_word} side by side"
    unshown = [
        c for c in layout.pooled_cols if not (layout.pooled_repeats and c == layout.repeat_col)
    ]
    if unshown:
        repeats += f"; {'/'.join(unshown)} not shown apart, pooled within each cluster"
    return repeats


def _resampled(
    layout: Any, cluster: str, clusters: Sequence[tuple[int, list[int]]]
) -> tuple[str, str]:
    """What the interval resamples, and the caveat lines on how few units it resamples."""
    by_top = [n for n, _ in clusters if n > 1]
    single = [technical[0] for n, technical in clusters if n == 1]
    phrases: list[str] = []
    caveat = ""
    if by_top:
        phrases.append(
            f"whole {_pooled_name(layout)} with all their fields ({_span(by_top)} per {cluster})"
        )
        if any(n in (2, 3) for n in by_top):
            caveat = (
                f"\nwith 2 to 3 {_pooled_name(layout)} per {cluster} the interval is only a guide"
            )
    if single or not by_top:
        if layout.technical_col:
            caveat = _technical_resampled(phrases, caveat, layout, cluster, single, by_top)
        else:
            phrases.append("whole fields")
    return "; or ".join(phrases), caveat


def _technical_resampled(
    phrases: list[str],
    caveat: str,
    layout: Any,
    cluster: str,
    single: list[int],
    by_top: list[int],
) -> str:
    """Add to ``phrases`` what is resampled within clusters of one top-level unit (whole
    technical repeats, or the fields of a single one); the caveat, updated."""
    technical_word = _named("well", layout.technical_col, (TECHNICAL_REPEAT_COLUMN,))
    technicals = _named("wells", layout.technical_col, (TECHNICAL_REPEAT_COLUMN,))
    several = [n for n in single if n > 1]
    if not single:
        phrases.append(
            f"whole {technicals} with their fields, or the fields where a "
            f"{cluster} has one {technical_word}"
        )
    if several:
        phrases.append(f"whole {technicals} with their fields ({_span(several)} per {cluster})")
    if single and all(n == 1 for n in single) and not by_top:
        phrases.append(f"its fields (one {technical_word} per {cluster})")
    elif any(n == 1 for n in single):
        phrases.append(f"the fields, where a {cluster} has one {technical_word}")
    if any(n in (2, 3) for n in several):
        caveat = f"\nwith 2 to 3 {technicals} the interval is only a guide"
    if any(n == 1 for n in single):
        caveat += (
            f"\nwith one {technical_word} the interval shows field-to-field "
            "variation only, not well-to-well"
        )
    return caveat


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
