"""The values a feature figure's statistics use, and the report's result beside a raw plot
(private; ``figures``, ``_html_figures``; owner, 2026-12-22).

The pairs under a plot are compared on the values drawn. The report's findings do not depend
on the view: the discovery (``sampling_unit.discovery``) normalises each feature to its
control whenever every control mean allows it. So the panels say which values their statistics
use (``values_label``), and under a raw plot the report's result for the feature is written
beside them (``report_result``): one row per condition against its control, every number read
from the discovery's table, none computed here. A pair without the control has no such result
and gets no row. When the discovery itself used raw values, the reason is said, by the rule
that decides it (``normalize.control_mean_problem``).
"""

from __future__ import annotations

import html
import textwrap
from typing import Any, NamedTuple

import pandas as pd
from matplotlib.figure import Figure

from .._control import compared_name, comparison_pairs
from .._figure_layout import CHARS_PER_INCH, LEGEND_FONT, LINE_INCHES, MARGIN, grow_bottom
from .._palette import INK, MUTED
from .._statistics_roles import EXPLORATORY_SCREEN, Q_UNPAIRED, REPRODUCIBILITY_ROLE, UNPAIRED_ROLE
from .._unpaired_declared import declared_unpaired
from .._wording import change, count, listing, p_value, shortened, unpaired_code
from ..metadata import CONDITION_COLUMN
from ..normalize import control_mean_problem
from ..sampling_unit import FeatureDiscovery
from ..sampling_unit._discovery_tests import paired_test_note
from ..sampling_unit._experiments import family_noun
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..schema import observation_words
from .setup import Setup

# The most conditions a sentence names before it counts the others.
_NAMED = 4
# The static figure's label and table, in inches or lines of the legend: the label's room, the
# gap between two columns, the height of a row and the fewest characters of a name.
LABEL_INCHES, COLUMN_GAP, ROW_LINES, MIN_NAME = 0.3, 0.3, 1.25, 16


class ReportResult(NamedTuple):
    """The report's result for one feature, as a small table: its title, its column names, a
    row of texts per condition and the sentences under it."""

    title: str
    columns: list[str]
    rows: list[list[str]]
    notes: list[str]


def values_label(setup: Setup) -> str:
    """The values the statistics under a figure drawn with ``setup`` use, the ones it draws."""
    return "on raw values" if setup.normalize is None else "on normalised values"


def report_result(
    discovery: Any,
    feature: str,
    conditions: list[Any],
    tables: tuple[pd.DataFrame, pd.DataFrame],
    setup: Setup,
) -> ReportResult | None:
    """What the report found for ``feature`` in the ``conditions`` of a raw figure, read from
    its ``discovery``; ``None`` without a discovery, or when it compared none of them.
    ``tables``: the raw observations and fields the figure draws, read only to say why the
    report could not normalise the feature."""
    if not isinstance(discovery, FeatureDiscovery) or not len(discovery.tests):
        return None
    settings = discovery.settings
    tests = discovery.tests[discovery.tests["feature"] == feature]
    named = comparison_pairs(settings.get("comparisons") or [])
    compared = tests["condition"].map(lambda c: named[c][0] if c in named else c)
    tests = tests[compared.isin(conditions).to_numpy()]
    if tests.empty:
        return None
    raw = tests[tests["normalised"].eq(False)]
    why = _why_raw(raw, feature, tables, setup, settings) if len(raw) else ""
    unit = observation_words(settings)[0]
    columns = ["condition", "d", f"adjusted p, {unit} level", "change"]
    across = _across(tests, settings)
    columns += [across[0]] if across[1] else []
    rows = [
        [
            str(row["condition"]),
            "–" if pd.isna(row["d"]) else f"{row['d']:+.2f}",
            p_value(row["q_cells"]),
            change(row["change"], row["paired_values"]),
            *across[1][i : i + 1],
        ]
        for i, row in enumerate(tests.to_dict("records"))
    ]
    title = _title(settings, every_raw=len(raw) == len(tests))
    return ReportResult(title, columns, rows, _notes(tests, raw, why, across[2], settings))


def _title(settings: dict[str, Any], every_raw: bool) -> str:
    """What the table is, against which control and on which values."""
    several = bool(settings.get("comparisons"))
    against = "each against its own control" if several else f"against {compared_name(settings)}"
    if every_raw:
        return f"The report's result for this feature, {against}: also on raw values"
    whole = settings.get("repeat_col") is None
    control = "its own control's mean" if several else "the control's mean"
    where = "over the whole table" if whole else "in the same repeat"
    return (
        f"The report's result for this feature, {against}: on normalised values (each value "
        f"divided by {control} {where})"
    )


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


def _notes(
    tests: pd.DataFrame, raw: pd.DataFrame, why: str, absent: str, settings: dict[str, Any]
) -> list[str]:
    """The sentences under the table: why raw values, the conditions not tested, what the
    changes compare, and what each adjusted p is for."""
    notes = []
    if why:
        whose = "" if len(raw) == len(tests) else f" for {listing(list(raw['condition']), _NAMED)}"
        notes.append(
            f"Raw values{whose}, since a feature is normalised only by a positive "
            f"control mean: {why}."
        )
    for status, rows in tests[tests["status"] != "ok"].groupby("status", sort=False):
        notes.append(
            f"No {observation_words(settings)[0]}-level test for "
            f"{listing(list(rows['condition']), _NAMED)}: {status}."
        )
    if len(raw) < len(tests) and tests["paired_values"].eq("raw").any():
        notes.append(
            "The change and the repeat means compare differences of the raw means, not ratios."
        )
    one, units = observation_words(settings)
    notes.append(
        f"The {one}-level result is {EXPLORATORY_SCREEN}: it describes the {units} imaged; its p "
        f"is adjusted over every feature and condition of the {family_noun(settings)}."
    )
    role = UNPAIRED_ROLE if Q_UNPAIRED in tests else REPRODUCIBILITY_ROLE
    return [*notes, absent or f"The test on the repeat means {role}."]


def draw_beside(figure: Figure, setup: Setup, result: ReportResult | None) -> None:
    """On a static figure: the values the statistics of its panels B and C use, above them,
    and ``result`` between the panels and the legend."""
    panels = figure.axes[1:]
    if panels:
        titles = max(ax.get_title(loc="left").count("\n") + 1 for ax in panels)
        y = _open_band(figure, LABEL_INCHES, panels, 0.16 * titles + 0.2)
        words = f"(B) and (C): statistics {values_label(setup)}, the values drawn above"
        _write(figure, MARGIN, y, words, color=INK, weight="bold")
    if result is not None:
        _draw_table(figure, result)


def _draw_table(figure: Figure, result: ReportResult) -> None:
    """``result`` above the figure's legend, each column as wide as its longest text."""
    width = figure.get_size_inches()[0] - 2 * MARGIN
    chars = int(width * CHARS_PER_INCH)
    title = textwrap.wrap(result.title, int(0.9 * chars))  # bold, so wider
    notes = textwrap.wrap(" ".join(result.notes), chars)
    others = [
        max(len(name), *(len(row[i]) for row in result.rows)) / CHARS_PER_INCH + COLUMN_GAP
        for i, name in enumerate(result.columns)
    ][1:]
    # The names take what the other columns leave, cut when longer.
    room = max(MIN_NAME, int((width - sum(others)) * CHARS_PER_INCH) - 3)
    cells = [result.columns, *([shortened(row[0], room), *row[1:]] for row in result.rows)]
    first = max(len(row[0]) for row in cells) / CHARS_PER_INCH + COLUMN_GAP
    lefts = [MARGIN, *(MARGIN + first + sum(others[:i]) for i in range(len(others)))]
    lines = len(title) + len(notes) + ROW_LINES * len(cells) + 1
    y = _open_band(figure, lines * LINE_INCHES + MARGIN)
    _write(figure, MARGIN, y, "\n".join(title), color=INK, weight="bold")
    y -= (len(title) + 0.4) * LINE_INCHES
    for number, row in enumerate(cells):
        for left, text in zip(lefts, row, strict=True):
            # On one baseline: a header without a descender would otherwise sit lower.
            colour = INK if number else MUTED
            _write(figure, left, y - LINE_INCHES, text, color=colour, va="baseline")
        y -= ROW_LINES * LINE_INCHES
    _write(figure, MARGIN, y - 0.3 * LINE_INCHES, "\n".join(notes), color=MUTED)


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
    style = {"va": "top", "fontsize": LEGEND_FONT, "linespacing": 1.3, **style}
    figure.text(left / width, y / height, text, **style)


def result_markup(result: ReportResult | None) -> str:
    """The table for the page, empty without a result."""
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
    return (
        f'<p class="panel-title"><strong>{html.escape(result.title)}</strong></p>'
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>'
        f'</table></div><p class="note">{html.escape(" ".join(result.notes))}</p>'
    )


__all__ = ["ReportResult", "draw_beside", "report_result", "result_markup", "values_label"]
