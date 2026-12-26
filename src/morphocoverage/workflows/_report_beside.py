"""The values a feature figure's statistics use, and the report's result beside a raw plot
(private; ``figures``, ``_html_figures``; owner, 2026-12-22).

The pairs under a plot are compared on the values drawn. The report's findings do not depend
on the view: the discovery (``sampling_unit.discovery``) normalises each feature to its
control whenever every control mean allows it. So each panel says what its statistics use
(``panel_words``), and under a raw plot the report's result for the feature is written
beside them (``report_result``): one row per condition against its control, every number read
from the discovery's table, none computed here. A pair without the control has no such result
and gets no row. When the discovery itself used raw values, the reason is said, by the rule
that decides it (``normalize.control_mean_problem``).
"""

from __future__ import annotations

import html
import textwrap
from collections.abc import Collection
from typing import Any, NamedTuple

import pandas as pd
from matplotlib.figure import Figure

from .._control import compared_name, comparison_pairs
from .._figure_layout import CHARS_PER_INCH, LEGEND_TEXT, MARGIN, grow_bottom, line_inches
from .._palette import INK, MUTED
from .._statistics_roles import EXPLORATORY_SCREEN, Q_UNPAIRED, REPRODUCIBILITY_ROLE, UNPAIRED_ROLE
from .._unpaired_declared import declared_unpaired
from .._wording import change, count, listing, p_value, shortened, unpaired_code
from ..metadata import CONDITION_COLUMN
from ..normalize import control_mean_problem
from ..plots_pairwise import CELL_PANEL, PAIRED_PANEL, PANEL_TITLES, panel_letters
from ..sampling_unit import FeatureDiscovery
from ..sampling_unit._discovery_tests import paired_test_note
from ..sampling_unit._experiments import family_noun
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..schema import observation_words
from ._rare_share import compared_columns, share_column
from .setup import Setup

# The most conditions a sentence names before it counts the others.
_NAMED = 4
# The static figure's label and table, in inches or lines of the legend: the gap under the
# label, the gap between two columns and the characters an inch of them holds (a short text is
# wider than the legend's average), the height of a row and the fewest characters of a name.
LABEL_GAP, COLUMN_GAP, COLUMN_CHARS, ROW_LINES, MIN_NAME = 0.12, 0.3, 13.5, 1.25, 16
# On a narrow figure: the smallest gap, and the characters of a line of a column's name.
LEAST_GAP, HEAD_CHARS = 0.1, 14


class ReportResult(NamedTuple):
    """The report's result for one feature, as a small table: its title, its column names, a
    row of texts per condition and the sentences under it."""

    title: str
    columns: list[str]
    rows: list[list[str]]
    notes: list[str]


def values_label(setup: Setup) -> str:
    """The values the exploratory statistics under a figure drawn with ``setup`` use."""
    return "on raw values" if setup.normalize is None else "on normalised values"


def panel_words(setup: Setup, feature: str, pairs: pd.DataFrame) -> dict[str, str]:
    """What each panel under a figure uses, by its key (``plots_pairwise.PANEL_TITLES``), from
    the figure's ``pairs``, empty for a panel without any. The paired test compares the log
    ratios of the repeat means when every value is positive, and dividing each repeat by its
    control leaves those as they are: its p is then the same in both views."""
    label = values_label(setup)
    words = dict.fromkeys(PANEL_TITLES, "")
    if pairs["d"].notna().any():
        words[CELL_PANEL] = f"statistics {label}, the values drawn above"
        if feature == share_column(setup):
            words[CELL_PANEL] = (
                f"statistics on the {setup.unit_words}, each 1 (in the state) or 0, {label}; "
                "each point above is the share of a field"
            )
    compared = pairs.loc[pairs["p_paired"].notna(), "paired_values"]
    if compared.eq("log ratios").any():  # the feature's scale, so of every pair
        whose = "" if setup.own_references is None else ", between conditions with the same control"
        words[PAIRED_PANEL] = (
            "compares the log ratios of the repeat means, "
            f"the same for raw and for normalised values{whose}"
        )
    elif len(compared):
        words[PAIRED_PANEL] = f"compares the differences between the repeat means, {label}"
    return words


def report_result(
    discovery: Any,
    feature: str,
    conditions: list[Any],
    tables: tuple[pd.DataFrame, pd.DataFrame],
    setup: Setup,
    panels: bool = True,
) -> ReportResult | None:
    """What the report found for ``feature`` in the ``conditions`` of a raw figure, read from
    its ``discovery``; ``None`` without a discovery, or when it compared none of them.
    ``tables``: the raw observations and fields the figure draws, read only to say why the
    report could not normalise the feature. ``panels``: the figure has panels B and C, C's
    adjusted p over other tests."""
    if not isinstance(discovery, FeatureDiscovery) or not len(discovery.tests):
        return None
    settings = discovery.settings
    tests = discovery.tests[discovery.tests["feature"] == feature]
    named = comparison_pairs(settings.get("comparisons") or [])
    compared = tests["condition"].map(lambda c: named[c][0] if c in named else c)
    tests = tests[compared.isin(conditions).to_numpy()]
    if tests.empty:
        return None
    # Only a test that ran says on which values: a row without a d (too few values, one value
    # everywhere) used none, whatever its column ``normalised`` holds.
    ran = tests[tests["d"].notna()]
    raw = ran[ran["normalised"].eq(False)]
    why = _why_raw(raw, feature, tables, setup, settings) if len(raw) else ""
    across = _across(tests, settings)
    columns = ["condition"]
    columns += ["d", f"adjusted p, {observation_words(settings)[0]} level"] if len(ran) else []
    columns += ["change", "change of the median", *([across[0]] if across[1] else [])]
    rows = [
        [
            str(row["condition"]),
            *(_exploratory(row) if len(ran) else []),
            change(row["change"], row["paired_values"]),
            change(row["median_change"], row["paired_values"]),
            *across[1][i : i + 1],
        ]
        for i, row in enumerate(tests.to_dict("records"))
    ]
    notes = [
        *_raw_notes(tests, ran, raw, why, settings),
        *_role_notes(tests, across, panels, settings),
    ]
    return ReportResult(_title(settings, ran, raw), columns, rows, notes)


def report_pointer(setup: Setup, discovery: Any) -> str:
    """Under a raw plot of a table with one feature, for which the report makes no discovery
    table: where its result is; empty otherwise, or when no condition is compared."""
    if discovery is not None or not setup.compares or len(compared_columns(setup)) > 1:
        return ""
    return (
        "The report's result for this feature, on normalised values where the control allows it, "
        "is in “Do the conditions differ?”."
    )


def _exploratory(row: dict[str, Any]) -> list[str]:
    """The cells of one condition's exploratory test: d and its adjusted p."""
    return ["–" if pd.isna(row["d"]) else f"{row['d']:+.2f}", p_value(row["q_cells"])]


def _title(settings: dict[str, Any], ran: pd.DataFrame, raw: pd.DataFrame) -> str:
    """What the table is, against which control and on which values the tests that ``ran``
    used (``raw``: those on raw values); no values when none ran."""
    several = bool(settings.get("comparisons"))
    against = "each against its own control" if several else f"against {compared_name(settings)}"
    title = f"The report's result for this feature, {against}"
    if ran.empty:
        return title
    if len(raw) == len(ran):
        return f"{title}: also on raw values"
    whole = settings.get("repeat_col") is None
    control = "its own control's mean" if several else "the control's mean"
    where = "over the whole table" if whole else "in the same repeat"
    but = f", but on raw values for {listing(list(raw['condition']), _NAMED)}" if len(raw) else ""
    return f"{title}: on normalised values (each value divided by {control} {where}){but}"


def _across(tests: pd.DataFrame, settings: dict[str, Any]) -> tuple[str, list[str], str]:
    """The test across repeats of each row: its column's name and cells (none when no row
    has a test for one reason, then the sentence that says it, last)."""
    unpaired = Q_UNPAIRED in tests
    q = tests[Q_UNPAIRED if unpaired else "q_paired"].astype(float)
    code = unpaired_code(settings)
    if q.isna().all() and not declared_unpaired(code):
        return "", [], paired_test_note(tests, code) or ""
    cells = [
        p_value(value)
        if pd.notna(value)
        else f"– ({count(n, 'repeat')})"
        if n < MIN_REPEATS and not unpaired
        else "– (not assessed)"
        for value, n in zip(q, tests["repeats"].astype(int), strict=True)
    ]
    return "adjusted p, repeat means", cells, ""


def _why_raw(
    raw: pd.DataFrame,
    feature: str,
    tables: tuple[pd.DataFrame, pd.DataFrame],
    setup: Setup,
    settings: dict[str, Any],
) -> str:
    """Why the report read ``raw``'s rows on raw values: per control, the mean that cannot
    divide them (``control_mean_problem``)."""
    objects, fovs = tables
    several = bool(settings.get("comparisons"))
    reasons = []
    for reference, rows in raw.groupby("control_condition", sort=False):
        control = {CONDITION_COLUMN: reference} if several else settings["control"]
        problem = control_mean_problem(
            objects,
            fovs,
            feature_cols=[feature],
            control=control,
            repeat_col=None if settings.get("repeat_col") is None else setup.pairing_col(fovs),
            leave_out_missing=True,
            **setup.common,
        )
        reason = problem or "the values cannot be divided by the control's mean"
        who = f"{listing(list(rows['condition']), _NAMED)}: " if several else ""
        reasons.append(f"{who}{reason}")
    return "; ".join(reasons)


def _raw_notes(
    tests: pd.DataFrame, ran: pd.DataFrame, raw: pd.DataFrame, why: str, settings: dict[str, Any]
) -> list[str]:
    """The sentences on the values: why raw ones, the conditions without an exploratory test,
    and a change that is no ratio."""
    notes = []
    if why:
        whose = "" if len(raw) == len(ran) else f" for {listing(list(raw['condition']), _NAMED)}"
        notes.append(
            f"Raw values{whose}, since a feature is normalised only by a positive "
            f"control mean: {why}."
        )
    for status, rows in tests[tests["status"] != "ok"].groupby("status", sort=False):
        notes.append(
            f"No {observation_words(settings)[0]}-level test for "
            f"{listing(list(rows['condition']), _NAMED)}: {status}."
        )
    if tests["paired_values"].eq("raw").any():
        notes.append("The change is a difference of the raw means, not a ratio.")
    return notes


def _role_notes(
    tests: pd.DataFrame,
    across: tuple[str, list[str], str],
    panels: bool,
    settings: dict[str, Any],
) -> list[str]:
    """What each test of the table is for, and the tests its adjusted p are over: the same
    family for both, another than that of the randomization test in the figure's ``panels``."""
    one, units = observation_words(settings)
    explored = tests["q_cells"].notna().any()
    notes = []
    if tests["d"].notna().any():
        notes.append(
            f"The {one}-level result is {EXPLORATORY_SCREEN}: it describes the {units} imaged."
        )
    if explored or across[1]:
        both = "Both adjusted p are" if explored and across[1] else "The adjusted p is"
        letter = panel_letters()[CELL_PANEL]
        than = f", not over the pairs of this figure as in {letter}" if panels else ""
        notes.append(
            f"{both} over every feature and condition of the {family_noun(settings)}{than}."
        )
    unpaired = Q_UNPAIRED in tests
    role = UNPAIRED_ROLE if unpaired else REPRODUCIBILITY_ROLE
    tested = tests[tests["p_paired"].notna()]
    same = not unpaired and len(tested) and tested["paired_values"].eq("normalised").all()
    logs = (
        "; it compares the log ratios of the means, the same for raw and for normalised values"
        if same
        else ""
    )
    return [*notes, across[2] or f"The test on the repeat means {role}{logs}."]


def draw_beside(
    figure: Figure, words: dict[str, str], result: ReportResult | None, pointer: str = ""
) -> None:
    """On a static figure: what each panel under its plot uses (``panel_words``), above them, and
    ``result``, or the sentence that points to it, between the panels and the legend."""
    panels = figure.axes[1:]
    chars = int((figure.get_size_inches()[0] - 2 * MARGIN) * CHARS_PER_INCH)
    letters = panel_letters()
    said = [f"({letters[panel]}): {text}" for panel, text in words.items() if text]
    lines = [part for text in said for part in textwrap.wrap(text, int(0.9 * chars))]
    line = line_inches(figure)
    if panels and lines:
        titles = max(ax.get_title(loc="left").count("\n") + 1 for ax in panels)
        room = len(lines) * line + LABEL_GAP
        y = _open_band(figure, room, panels, 0.16 * titles + 0.2)
        _write(figure, MARGIN, y, "\n".join(lines), color=INK, weight="bold")
    if result is not None:
        _draw_table(figure, result)
    elif pointer:
        lines = textwrap.wrap(pointer, int(0.94 * chars))
        y = _open_band(figure, (len(lines) + 1) * line + MARGIN)
        _write(figure, MARGIN, y, "\n".join(lines), color=INK)


def _column_widths(columns: list[str], rows: list[list[str]]) -> list[float]:
    """The width in inches of every column but the first: that of its longest line of text."""
    lines = [[*name.split("\n"), *(row[i] for row in rows)] for i, name in enumerate(columns)]
    return [max(len(line) for line in column) / COLUMN_CHARS for column in lines[1:]]


def _headings(columns: list[str], rows: list[list[str]], width: float) -> list[str]:
    """The names of the columns, each on one line, or on several where the table would
    otherwise pass the ``width`` of the figure."""
    texts = _column_widths(columns, rows)
    if sum(texts) + len(texts) * LEAST_GAP + MIN_NAME / COLUMN_CHARS <= width:
        return columns
    return [textwrap.fill(name, HEAD_CHARS) for name in columns]


def _column_lefts(columns: list[str], rows: list[list[str]], width: float) -> tuple[list, int]:
    """Where each column of the table starts, in inches, and the characters its names keep:
    each as wide as its longest text, the names what the others leave; on a narrow figure the
    gaps shrink, so the last column stays clear of the edge."""
    texts = _column_widths(columns, rows)
    left = width - sum(texts)
    room = max(MIN_NAME, int((left - len(texts) * COLUMN_GAP) * COLUMN_CHARS))
    names = [columns[0], *(shortened(row[0], room) for row in rows)]
    first = max(len(name) for name in names) / COLUMN_CHARS
    gap = min(COLUMN_GAP, max(LEAST_GAP, (left - first) / max(1, len(texts))))
    lefts = [MARGIN]
    for wide in [first, *texts][: len(texts)]:
        lefts.append(lefts[-1] + wide + gap)
    return lefts, room


def _draw_table(figure: Figure, result: ReportResult) -> None:
    """``result`` above the figure's legend."""
    width = figure.get_size_inches()[0] - 2 * MARGIN
    chars = int(width * CHARS_PER_INCH)
    title = textwrap.wrap(result.title, int(0.9 * chars))  # bold, so wider
    notes = textwrap.wrap(" ".join(result.notes), int(0.94 * chars))  # clear of the edge
    heads = _headings(result.columns, result.rows, width)
    lefts, room = _column_lefts(heads, result.rows, width)
    cells = [heads, *([shortened(row[0], room), *row[1:]] for row in result.rows)]
    more = max(name.count("\n") for name in heads)  # the lines of the names beyond one
    lines = len(title) + len(notes) + ROW_LINES * len(cells) + more + 1
    line = line_inches(figure)
    y = _open_band(figure, lines * line + MARGIN)
    _write(figure, MARGIN, y, "\n".join(title), color=INK, weight="bold")
    y -= (len(title) + 0.4 + more) * line
    for number, row in enumerate(cells):
        for left, text in zip(lefts, row, strict=True):
            # On one baseline, a name of several lines with its last: a header without a
            # descender would otherwise sit lower.
            colour = INK if number else MUTED
            _write(figure, left, y - line, text, color=colour, va="baseline")
        y -= ROW_LINES * line
    _write(figure, MARGIN, y - 0.3 * line, "\n".join(notes), color=MUTED)


def _open_band(figure: Figure, inches: float, below: Any = (), above: float = 0.0) -> float:
    """Room of ``inches`` in ``figure`` over the axes ``below`` (and ``above`` inches of their
    titles) and the legend, which keep their place from the bottom; without axes, over the
    legend. The top of the room, in inches from the bottom."""
    before = figure.get_size_inches()[1]
    held = [(ax, ax.get_position().y0 * before) for ax in below]
    legend = figure.legend_artist
    x, y = legend.get_position()
    top = figure.legend_inches
    if held:
        top = max(ax.get_position().y1 for ax in below) * before + above
    grow_bottom(figure, inches)
    total = before + inches
    legend.set_position((x, y * before / total))
    for ax, bottom in held:
        box = ax.get_position()
        ax.set_position([box.x0, bottom / total, box.width, box.height])
    return top + inches


def _write(figure: Figure, left: float, y: float, text: str, **style: Any) -> None:
    """``text`` with its top left corner (its line with ``va``) ``left`` and ``y`` inches from the
    bottom left of the figure."""
    width, height = figure.get_size_inches()
    style = {"va": "top", **LEGEND_TEXT, **style}
    figure.text(left / width, y / height, text, **style)


def result_markup(result: ReportResult | None, above: Collection[str] = ()) -> str:
    """The table for the page, empty without a result, and the sentences under it but those the
    page says once ``above`` every figure."""
    if result is None:
        return ""
    head = "".join(f"<th>{html.escape(name)}</th>" for name in result.columns)
    rows = "".join(
        "<tr>"
        + "".join(
            f'<td class="num">{html.escape(cell)}</td>' if i else f"<td>{html.escape(cell)}</td>"
            for i, cell in enumerate(row)
        )
        + "</tr>"
        for row in result.rows
    )
    notes = html.escape(" ".join(note for note in result.notes if note not in above))
    return (
        f'<p class="panel-title"><strong>{html.escape(result.title)}</strong></p>'
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>'
        "</table></div>" + (f'<p class="note">{notes}</p>' if notes else "")
    )
