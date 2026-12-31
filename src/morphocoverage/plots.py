"""PlotsOfData-style plots of single features, with the field as the sampling unit.

Postma and Goedhart's PlotsOfData shows every value as a point beside a
summary; SuperPlots keep the biological repeats apart. These plots do the same
for one feature per figure: within each condition the biological repeats (the
repeat column) sit side by side, every object is a jittered point in its
condition's colour (``_palette``, the same as the HTML report's), shaped by
technical repeat (the MorphoBricks ``technical_repeat`` column, a well or a
dish, or the column ``technical_col`` names; never a biological repeat), and
each biological repeat carries its median and the range that holds the middle
half of its objects (the quartiles). They describe how the objects spread, not
how sure the median is: no box and no interval is drawn, and the legend (at the
bottom) says so (owner, 25 December 2026). Under each condition, its n: the
objects, the fields and the biological repeats drawn.

Every column of FOV identity that the figure does not place (condition,
repeat or technical repeat) is pooled within a cluster, never merged: with
``repeat_col=None`` on several repeats that reuse well names, well ``A`` of
each repeat stays its own technical repeat, which the legend says. An analysis-group column
(``group_cols``) that the figure does not place raises instead, since the figure would pool
the groups the caller asked to keep apart: name it as ``condition_col``, ``repeat_col`` or
``technical_col``, or leave it out of ``group_cols``. A ``repeat_group`` in ``group_cols``
is the biological-repeat level: the figure places it where it places ``biological_repeat``
otherwise, labelled by its values (``_repeat_groups.repeat_level``; both in ``group_cols``
raise, since a figure has one repeat level).

Limits keep the figures legible and are arguments: at most ``max_conditions``
conditions per figure (more are split evenly over several figures), at most
``max_repeats`` biological repeats side by side (more are pooled into one
cluster per condition, and the legend says so), at most ``max_technical``
shapes (up to 8; more technical repeats of a biological repeat share small
dots), at most ``max_features`` features per call (more raise, so the caller
chooses). A column named explicitly that the tables do not hold raises; only
the default ``condition`` and ``biological_repeat`` columns may be absent. The layout's
columns are read from the FOV table (or, when only the observations carry
one, from each field's observations, which must agree); a field with no
value in one of them raises, since it cannot be placed. Every cluster draws
its jitter from its own generator, seeded from
``random_state``, the feature, the condition and the repeat, so a figure does
not change with the other features or conditions of the call. Figures are
``matplotlib.figure.Figure`` objects built without pyplot, so they display in
a notebook and save with ``savefig`` without touching global state. Each carries
``cluster_summaries``: per cluster drawn, its condition, ``biological_repeat`` (``None`` when
pooled), x position and width, its number of values ``n``, its ``median`` and quartiles
(``quartile_low``, ``quartile_high``), ``from_zero``, whether its value axis starts at 0
(values relative to the control), and ``caption``, what it shows (one clause per line),
so another rendering (the HTML report's) draws the same numbers. The caption is the figure's
legend, at its bottom (``_figure_layout``); its title is the feature.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ._checks import as_count, is_integer
from ._figure_layout import SIDE_BY_SIDE, sentences, set_legend
from ._palette import (
    FONT,
    GREY,
    MARKERS,
    MUTED,
    condition_palette,
    from_zero,
    style_axes,
)
from ._plain_words import row_units
from ._plots_clusters import _draw_cluster, _mask, _most_technical
from ._plots_text import (
    RELATIVE,
    axis_name,
    condition_counts,
    in_lines,
    legend,
    many_technical,
    title,
    without_objects,
)
from ._repeat_groups import declared_conditions, named_by_id, repeat_level
from ._seeds import group_rng
from ._single_values import single_values
from ._style import condition_name, low_to_high
from ._wording import shortened
from .data_check import validate_input_tables
from .metadata import (
    CONDITION_COLUMN,
    MORPHOBRICKS_GROUP_COLUMNS,
    REPEAT_COLUMN,
    TECHNICAL_REPEAT_COLUMN,
    column_names,
    empty_values,
    sorted_labels,
)
from .schema import ValidatedInput, fov_positions, observation_words

MAX_CONDITIONS = 12
MAX_REPEATS = SIDE_BY_SIDE
MAX_TECHNICAL = 8
MAX_FEATURES = 24
# The longest condition name written in full under the plot.
NAME_CHARACTERS = 30
# The x axis: one slot per biological repeat, a gap between conditions, and the inches a
# slot takes.
GAP = 0.8
INCHES_PER_SLOT = 0.45
# Many conditions get narrower slots, so the figure fits the width of a journal page where it can.
PAGE_INCHES, LEAST_SLOT = 7.0, 0.2
# The least height of the plot itself.
LEAST_HEIGHT = 1.8


@dataclass(frozen=True)
class _Layout:
    """How the tables split into clusters: the columns used and their distinct values.

    ``pooled_cols`` are the columns of FOV identity above the technical
    repeat that a cluster pools (the repeat column when there are too many
    repeats to show, identity columns the figure does not place): the
    cluster's top-level units.
    """

    condition_col: str | None
    repeat_col: str | None
    technical_col: str | None
    conditions: list[Any]
    repeats: list[Any]
    pooled_repeats: bool
    max_repeats: int
    pooled_cols: tuple[str, ...] = ()


def _field_metadata(data: ValidatedInput, columns: Sequence[str | None]) -> pd.DataFrame:
    """The layout's columns for every acquired field, from the FOV table.

    A column only the observations carry is taken from each field's
    observations, which must agree; a field without observations then has no
    value there and raises, as the validator does for a group column. A missing
    value in the FOV table, or in the observations, raises: that field cannot be placed.
    """
    fields = data.fovs.reset_index(drop=True)
    positions = fov_positions(data, data.fovs)
    meta = pd.DataFrame(index=fields.index)
    for column in dict.fromkeys(c for c in columns if c is not None):
        source = fields[column] if column in fields.columns else data.objects[column]
        missing = int(empty_values(source).sum())
        if missing:
            table = "FOV table" if column in fields.columns else "observations"
            raise ValueError(
                f"{missing} rows of the {table} have no {column!r} value, so their fields "
                "cannot be placed in the figure; fill it in"
            )
        if column in fields.columns:
            meta[column] = fields[column].to_numpy()
            continue
        by_field = pd.Series(data.objects[column].to_numpy()).groupby(positions)
        if (by_field.nunique() > 1).any():
            raise ValueError(
                f"{column!r} varies within a field's observations; a field lies in one "
                "cluster, so give each field one value (in the FOV table)"
            )
        placed = by_field.first().reindex(meta.index)
        if placed.isna().any():
            raise ValueError(
                f"{int(placed.isna().sum())} fields without observations have no {column!r} "
                f"value, since only the observations carry it; add {column!r} to the FOV "
                "table, so fields without observations keep their place"
            )
        meta[column] = placed.to_numpy()
    return meta


def _column(columns: set[str], column: str | None, default: str | None, name: str) -> str | None:
    """``column`` when the tables have it, ``None`` when it is an absent default; else raise."""
    if column is None or column in columns:
        return column
    if column == default:
        return None
    raise ValueError(
        f"{name} {column!r} is not a column of the tables; name an existing column, or pass "
        f"{name}=None"
    )


def _layout(
    data: ValidatedInput,
    condition_col: str | None,
    repeat_col: str | None,
    technical_col: str | None,
    max_repeats: int,
    control: Any = None,
) -> _Layout:
    """Resolve the condition, repeat and technical columns and their values.

    The technical-repeat column is ``technical_col``, else the MorphoBricks
    ``technical_repeat`` column when present, never another column. An
    analysis-group column the layout does not place raises. Conditions and
    repeats are drawn in sorted order, the ``control`` condition first, never
    in the order of the table's rows.
    """
    columns = set(data.objects.columns) | set(data.fovs.columns)
    # The biological-repeat level: repeat_group when the analysis groups name it (#642).
    level = repeat_level(data.group_cols)
    if repeat_col == REPEAT_COLUMN:
        repeat_col = level
    # condition_col=None or repeat_col=None asks for that column to be pooled.
    pooled_on_request = [
        default
        for default, argument in zip((CONDITION_COLUMN, level), (condition_col, repeat_col))
        if argument is None
    ]
    condition_col = _column(columns, condition_col, CONDITION_COLUMN, "condition_col")
    repeat_col = _column(columns, repeat_col, level, "repeat_col")
    if technical_col is None:
        technical_col = TECHNICAL_REPEAT_COLUMN if TECHNICAL_REPEAT_COLUMN in columns else None
    else:
        technical_col = _column(columns, technical_col, None, "technical_col")
    placed = (condition_col, repeat_col, technical_col)
    unplaced = [c for c in data.group_cols if c not in (*placed, *pooled_on_request)]
    if unplaced:
        raise ValueError(
            f"group_cols {list(data.group_cols)} hold {unplaced}, which the figure does not "
            "place, so its clusters would pool those groups; name the column as condition_col, "
            "repeat_col or technical_col, or leave it out of group_cols to pool it"
        )
    meta = _field_metadata(data, placed)
    observed = meta.iloc[fov_positions(data, data.fovs)]
    conditions = sorted_labels(observed[condition_col], control) if condition_col else [None]
    repeats = sorted_labels(observed[repeat_col]) if repeat_col else [None]
    pooled = len(repeats) > max_repeats
    identity = [c for c in data.fov_key if c != data.fov_col and c not in placed]
    pooled_cols = ([repeat_col] if pooled else []) + identity
    return _Layout(
        condition_col,
        repeat_col,
        technical_col,
        conditions,
        [None] if pooled else repeats,
        pooled,
        max_repeats,
        tuple(pooled_cols),
    )


def plots_of_data(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    condition_col: str | None = MORPHOBRICKS_GROUP_COLUMNS[0],
    repeat_col: str | None = MORPHOBRICKS_GROUP_COLUMNS[1],
    technical_col: str | None = None,
    random_state: int = 0,
    max_conditions: int = MAX_CONDITIONS,
    max_repeats: int = MAX_REPEATS,
    max_technical: int = MAX_TECHNICAL,
    max_features: int = MAX_FEATURES,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    value_note: str | None = None,
    units: Mapping[str, str] | None = None,
    control: Mapping[str, Any] | None = None,
    highlight: Sequence[Any] = (),
) -> dict[str, list[Figure]]:
    """One or more figures per feature (see the module); keys are the feature names.

    ``features`` must be columns of the tables and at most ``max_features``.
    ``repeat_col`` holds the biological repeats, drawn side by side. At
    ``biological_repeat`` (the default) it is the biological-repeat level of the analysis
    groups (``_repeat_groups.repeat_level``): ``repeat_group`` when ``group_cols`` name it,
    the repeats then labelled by their repeat groups, never by folder label; ``group_cols``
    naming both columns raise.
    ``technical_col`` names the technical-repeat column (a well, a dish;
    never a biological repeat), in the FOV table or the observations; by
    default the MorphoBricks ``technical_repeat`` column, else none (another
    column is never taken for it). Without a condition column every object
    is one group; without a repeat column each condition is one cluster.
    ``condition_col`` and ``repeat_col`` may name absent columns only at
    their defaults; any other absent column raises, and so does an
    analysis-group column none of the three names.
    ``value_note`` is added to the value axis label, for example
    ``"relative to control"`` for normalised values, whose axis starts at 0 (lower for
    negative values); else ``units``, each feature's unit where
    known (``{"Nuclei__area": "um^2"}``), names the axis
    (``_plots_text.axis_name``). Conditions are drawn in sorted order, the ``control``
    condition (``{"condition": "MOCK"}``) first.
    Each figure colours its own conditions (``_palette.condition_palette``, the control in
    the first colour): past 12 in one figure, only the control and the ``highlight``
    conditions keep a colour, the others are grey and the legend says so. Each carries its
    colours as ``colours``.
    """
    if not (features := list(column_names(features, "features"))):
        raise ValueError("features must name at least one column")
    max_features = as_count(max_features, "max_features")
    if len(features) > max_features:
        raise ValueError(
            f"{len(features)} features asked for, more than max_features={max_features}: "
            "choose the features to plot"
        )
    max_conditions, max_repeats, max_technical = _counts(max_conditions, max_repeats, max_technical)
    if condition_col is not None:
        named = [*declared_conditions(control, condition_col), *highlight]
        objects, fovs = named_by_id(objects, fovs, {condition_col: named}, condition_col)[:2]
    data = validate_input_tables(
        objects,
        fovs=fovs,
        feature_cols=features,
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
    )
    first = dict(control or {}).get(condition_col) if condition_col is not None else None
    layout = _layout(data, condition_col, repeat_col, technical_col, max_repeats, first)
    shapes = MARKERS[:max_technical]
    meta = _field_metadata(
        data,
        [layout.condition_col, layout.repeat_col, layout.technical_col, *layout.pooled_cols],
    )
    observed = meta.iloc[fov_positions(data, data.fovs)].reset_index(drop=True)
    plot = _Plot(
        data=data,
        layout=layout,
        meta=meta,
        observed=observed,
        random_state=random_state,
        shapes=shapes,
        first=first,
        highlight=highlight,
        value_note=value_note,
        units=units or {},
    )
    return {feature: _feature_figures(plot, feature, max_conditions) for feature in features}


def _counts(max_conditions: Any, max_repeats: Any, max_technical: Any) -> tuple[int, int, int]:
    """The most conditions, repeats and technical repeats, checked
    positive integers (technical repeats no more than the shapes told apart)."""
    for name, value in (
        ("max_conditions", max_conditions),
        ("max_repeats", max_repeats),
        ("max_technical", max_technical),
    ):
        if not is_integer(value) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    max_conditions, max_repeats = int(max_conditions), int(max_repeats)
    max_technical = int(max_technical)
    if max_technical > len(MARKERS):
        raise ValueError(
            f"max_technical can be at most {len(MARKERS)}, the shapes that can be told apart"
        )
    return max_conditions, max_repeats, max_technical


@dataclass(frozen=True)
class _Plot:
    """What every figure of one ``plots_of_data`` call shares: the data, the layout, every
    field's metadata and every observation's, and the settings."""

    data: ValidatedInput
    layout: _Layout
    meta: pd.DataFrame
    observed: pd.DataFrame
    random_state: int
    shapes: Sequence[str]
    first: Any
    highlight: Sequence[Any]
    value_note: str | None
    units: Mapping[str, str]


class _Slots(NamedTuple):
    """A figure's conditions on the x axis: the repeats each holds, where each starts, and
    the axis' whole span."""

    chunk: list[Any]
    present: list[list[Any]]
    starts: np.ndarray
    span: float


def _feature_figures(plot: _Plot, feature: str, max_conditions: int) -> list[Figure]:
    """One feature's figures: its conditions split into parts of at most ``max_conditions``,
    each part led by the control."""
    values = plot.data.feature_values(feature)
    figures = []
    # Every part of a split figure starts with the control, so each condition is drawn
    # beside the one it is compared with.
    conditions = list(plot.layout.conditions)
    lead = conditions[:1] if len(conditions) > 1 and conditions[0] == plot.first else []
    rest = conditions[len(lead) :]
    room = max(max_conditions - len(lead), 1)
    size = -(-len(rest) // -(-len(rest) // room))
    for start in range(0, len(rest), size):
        chunk = lead + rest[start : start + size]
        shown = len(chunk) - len(lead)
        part = (
            f" ({'conditions' if shown > 1 else 'condition'} "
            f"{low_to_high(start + 1, start + shown)} of {len(rest)}"
            + (", with the control)" if lead else ")")
            if len(rest) > size
            else ""
        )
        figures.append(_figure(plot, feature, values, chunk, part))
    return figures


def _figure(
    plot: _Plot,
    feature: str,
    values: np.ndarray,
    chunk: list[Any],
    part: str,
) -> Figure:
    """The figure of one part (``chunk``) of a feature's conditions, with its caption."""
    layout, observed = plot.layout, plot.observed
    # The legend describes the clusters of this figure only, not those of its other parts.
    in_chunk = np.logical_or.reduce([_mask(observed, layout.condition_col, c) for c in chunk])
    n_technical = _most_technical(observed[in_chunk], layout)
    # Each part its own colours, the control's first (owner, 2026-10-05).
    colours = condition_palette(chunk, plot.first, plot.highlight)
    slots = _slots(observed, layout, chunk)
    single = single_values(plot.data.observations, plot.data.observation_unit)
    slot = INCHES_PER_SLOT / 2 if single else INCHES_PER_SLOT
    slot = min(slot, max(LEAST_SLOT, (PAGE_INCHES - 2.0) / slots.span))
    figure = Figure(figsize=(max(PAGE_INCHES, slot * slots.span + 2.0), 3.6))
    ax = figure.add_subplot(111)
    beside = legend(ax, layout, plot.shapes, n_technical)
    summaries, repeat_labels = _draw_clusters(plot, ax, feature, values, slots, colours)
    figure.from_zero = plot.value_note == RELATIVE
    if figure.from_zero:
        from_zero(ax)
    counts = [condition_counts(plot, c, values) for c in chunk]
    longest, slant = _label_axes(figure, slots, repeat_labels, counts, beside)
    rows = row_units(plot.data)
    ax.set_ylabel(in_lines(axis_name(feature, plot.value_note, plot.units.get(feature))))
    words = title(
        feature,
        part,
        layout,
        observation_words(plot.data),
        rows[1] if rows else None,
        spread=not single or layout.pooled_repeats,
    )
    if n_technical > len(plot.shapes):
        words += f"\n{many_technical(layout, n_technical, len(plot.shapes))}"
    # The feature on top; what the figure shows is its legend, at the bottom.
    pad = 20 + (3.0 * longest if slant else 0)  # above the slanted names
    ax.set_title(f"{feature}{part}", fontsize=11, weight="bold", loc="left", pad=pad)
    style_axes(ax)
    ax.tick_params(labelsize=FONT - 2)
    ax.yaxis.label.set_size(FONT - 1)
    figure.tight_layout()
    # Long slanted names leave the plot its height.
    if (short := LEAST_HEIGHT - ax.get_position().height * figure.get_size_inches()[1]) > 0:
        figure.set_size_inches(figure.get_size_inches()[0], 3.6 + short)
        figure.tight_layout()
    greyed = sum(colour == GREY for colour in colours.values())
    if greyed:
        words += (
            f"\nin colour the control and the highlighted conditions; the other {greyed} in grey"
        )
    words += without_objects(plot, chunk)
    figure.cluster_summaries = pd.DataFrame(summaries)
    figure.caption = words
    figure.colours = colours
    figure.wells = n_technical
    held = layout.repeat_col is not None
    figure.repeats = observed[layout.repeat_col].nunique() if held else 0
    set_legend(figure, [sentences(words)])
    return figure


def _slots(observed: pd.DataFrame, layout: _Layout, chunk: list[Any]) -> _Slots:
    """Each condition as wide as the repeats it holds: a slot of 1 per repeat, a gap of
    ``GAP`` between conditions, so repeats imaged for other conditions take no room."""
    present = [
        [
            r
            for r in layout.repeats
            if (
                _mask(observed, layout.condition_col, c) & _mask(observed, layout.repeat_col, r)
            ).any()
        ]
        for c in chunk
    ]
    starts = np.cumsum([0.0] + [max(len(p), 1) + GAP for p in present[:-1]])
    span = starts[-1] + max(len(present[-1]), 1)
    return _Slots(chunk, present, starts, span)


def _draw_clusters(
    plot: _Plot,
    ax: Axes,
    feature: str,
    values: np.ndarray,
    slots: _Slots,
    colours: Mapping[Any, str],
) -> tuple[list[dict[str, Any]], list[tuple[float, str]]]:
    """Every cluster of the figure drawn, condition by condition and repeat by repeat; each
    cluster's median and quartiles, and the repeat names to write above the clusters."""
    layout, observed = plot.layout, plot.observed
    repeat_labels: list[tuple[float, str]] = []
    summaries = []
    width = 1.0
    for index, condition in enumerate(slots.chunk):
        in_condition = _mask(observed, layout.condition_col, condition)
        for j, repeat in enumerate(slots.present[index]):
            rows = in_condition & _mask(observed, layout.repeat_col, repeat)
            x = slots.starts[index] + j + 0.5
            # A generator per cluster: no figure depends on the others of the call.
            rng = group_rng(
                plot.random_state,
                {"feature": feature, "condition": condition, REPEAT_COLUMN: repeat},
            )
            quartiles = _draw_cluster(
                ax, (x, width), rows, values, observed, layout, colours[condition], rng
            )
            summaries.append(
                {"condition": condition, REPEAT_COLUMN: repeat, "x": x, "width": width}
                | {"n": int((rows & np.isfinite(values)).sum())}
                | dict(zip(("quartile_low", "median", "quartile_high"), quartiles, strict=True))
            )
            # CellPatcher's "single" names a folder level the data did not have.
            if repeat is not None and str(repeat) != "single":
                repeat_labels.append((x, str(repeat)))
    return summaries, repeat_labels


def _label_axes(
    figure: Figure,
    slots: _Slots,
    repeat_labels: list[tuple[float, str]],
    counts: list[list[str]],
    beside: float,
) -> tuple[int, bool]:
    """The condition names under the axis, each with its n (``counts``: a line each, one line
    under a slanted name), and the repeat names above it (``beside``: the inches that the shapes'
    legend takes); the longest repeat name, and whether the names are slanted."""
    ax = figure.axes[0]
    chunk, present, starts, span = slots
    slot = (figure.get_size_inches()[0] - 1.3 - beside) / (span + 0.8)
    ax.set_xticks([b + max(len(p), 1) / 2 for b, p in zip(starts, present, strict=True)])
    ax.set_xlim(-0.4, span + 0.4)
    # A long name is cut (the figure's data holds it whole), so the plot keeps its room.
    names = [None if c is None else shortened(condition_name(c), NAME_CHARACTERS) for c in chunk]
    # Slanted when a line is wider than its condition; about 0.075 in a character at 9 pt.
    lines = [max(map(len, filter(None, (name, *n)))) for name, n in zip(names, counts, strict=True)]
    room = [(max(len(p), 1) + GAP) * slot for p in present]
    many = any(0.075 * line > inches for line, inches in zip(lines, room, strict=True))
    under = [", ".join(n) if many else "\n".join(n) for n in counts]
    ax.set_xticklabels(
        ["\n".join(filter(None, words)) for words in zip(names, under, strict=True)],
        # Steeper where the two lines of a name would run into the next name.
        rotation=(30 if min(room) > 0.6 else 60) if many else 0,
        ha="right" if many else "center",
    )
    # Slanted when a repeat's name is wider than its slot, so neighbours never run
    # into each other ("2026_03_022026_03_09"); about 0.063 in a character at 8 pt.
    longest = max((len(label) for _, label in repeat_labels), default=0)
    slant = 0.063 * longest > 0.9 * slot
    for x, label in repeat_labels:
        ax.annotate(
            label,
            (x, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(-3, 3) if slant else (0, 0),
            textcoords="offset points",
            ha="left" if slant else "center",
            va="bottom",
            rotation=40 if slant else 0,
            rotation_mode="anchor",
            fontsize=8,
            color=MUTED,
        )
    return longest, slant


__all__ = [
    "MAX_CONDITIONS",
    "MAX_FEATURES",
    "MAX_REPEATS",
    "MAX_TECHNICAL",
    "plots_of_data",
]
