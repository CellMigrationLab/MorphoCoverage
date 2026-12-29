"""The values a feature figure's statistics use, and the report's result beside the plot
(private; ``figures``, ``_html_figures``; owner, 2026-12-22).

The pairs under a plot are the report's own, whatever values are drawn: each panel says what its
statistics use (``panel_words``). The report's result for the feature is written beside them
(``report_result``): one row per condition against its control, with the fold changes, every
number read from the discovery's table, none computed here. A pair without the control has no such
result and gets no row. When the discovery itself used raw values, the reason is said, by the rule
that decides it (``normalize.control_mean_problem``).
"""

from __future__ import annotations

import html
from typing import Any, NamedTuple

import pandas as pd

from .._control import compared_name, comparison_pairs
from .._gels import apart_in
from .._statistics_roles import EXPLORATORY_SCREEN, P_UNPAIRED
from .._unpaired_declared import declared_unpaired
from .._wording import change, count, listing, p_value, unpaired_code
from ..metadata import CONDITION_COLUMN
from ..normalize import control_mean_problem
from ..plots_pairwise import CELL_PANEL, PAIRED_PANEL, PANEL_TITLES, SIZE_PANEL
from ..sampling_unit import FeatureDiscovery
from ..sampling_unit._discovery_tests import paired_test_note
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.repeats_verdict import GELS_APART, medians_differ
from ..schema import observation_words
from ._rare_share import share_column
from .setup import Setup

# The most conditions a sentence names before it counts the others.
_NAMED = 4


class ReportResult(NamedTuple):
    """The report's result for one feature, as a small table: its title, its column names, a
    row of texts per condition and the sentences under it."""

    title: str
    columns: list[str]
    rows: list[list[str]]
    notes: list[str]


def panel_words(setup: Setup, feature: str, pairs: pd.DataFrame) -> dict[str, str]:
    """What each panel under a figure uses, by its key (``plots_pairwise.PANEL_TITLES``), from
    the figure's ``pairs``, empty for a panel without any: the same whether the figure draws raw
    or normalised values."""
    words = dict.fromkeys(PANEL_TITLES, "")
    tested = pairs[pairs["p"].notna()]
    if len(tested):
        divided, same = (tested[c].astype(bool) for c in ("normalised", "balanced"))
        values = "normalised values" if divided.any() else "raw values"
        values += " where the control allows it" if divided.any() and not divided.all() else ""
        if feature == share_column(setup):
            values = f"the {setup.unit_words}, each 1 (in the state) or 0, as {values}"
        where = "" if same.all() else " where their numbers differ"
        number = f"the same number of {setup.unit_words} from each repeat{where}, "
        words[CELL_PANEL] = (
            f"calculated on {values}, {number if same.any() else ''}"
            "in the repeats that hold both conditions"
        )
        if feature == share_column(setup):
            words[CELL_PANEL] += "; each point above is the share of a field"
    words[SIZE_PANEL] = words[CELL_PANEL]
    compared = pairs.loc[pairs["p_paired"].notna(), "paired_values"]
    if compared.eq("log ratios").any():  # the feature's scale, so of every pair
        words[PAIRED_PANEL] = "compares the log ratios of the repeat means"
    elif len(compared):
        words[PAIRED_PANEL] = "compares the differences between the repeat means, on raw values"
    return words


def report_result(
    discovery: Any,
    feature: str,
    conditions: list[Any],
    tables: tuple[pd.DataFrame, pd.DataFrame],
    setup: Setup,
    panels: bool = True,
) -> ReportResult | None:
    """What the report found for ``feature`` in the ``conditions`` of a figure, read from
    its ``discovery``; ``None`` without a discovery, or when it compared none of them.
    ``tables``: the raw observations and the fields, read only to say why the
    report could not normalise the feature. ``panels``: the figure has its panels, the last one's
    p over other tests."""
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
    columns += ["Cohen's d", "p, randomization test"] if len(ran) else []
    folds = not tests["paired_values"].eq("raw").any()
    what = "fold change" if folds else "change"
    columns += [f"{what} of the mean"]
    medians = medians_differ(tests["change"], tests["median_change"])
    columns += [f"{what} of the median"] if medians else []
    columns += [across[0]] if across[1] else []
    rows = [
        [
            str(row["condition"]),
            *(_exploratory(row) if len(ran) else []),
            change(row["change"], row["paired_values"]),
            *([change(row["median_change"], row["paired_values"])] if medians else []),
            *across[1][i : i + 1],
        ]
        for i, row in enumerate(tests.to_dict("records"))
    ]
    notes = [
        *_raw_notes(tests, ran, raw, why, settings),
        *_role_notes(tests, across, panels, settings),
    ]
    return ReportResult(_title(settings, ran, raw, folds), columns, rows, notes)


def _exploratory(row: dict[str, Any]) -> list[str]:
    """The cells of one condition's exploratory test: d and its p."""
    return ["–" if pd.isna(row["d"]) else f"{row['d']:+.2f}", p_value(row["p_cells"])]


def _title(settings: dict[str, Any], ran: pd.DataFrame, raw: pd.DataFrame, folds: bool) -> str:
    """What the table is, against which control and on which values the tests that ``ran``
    used (``raw``: those on raw values); no values when none ran. ``folds``: the repeat means are
    compared as ratios, not as raw differences (a feature with zero or negative values)."""
    several = bool(settings.get("comparisons"))
    against = (
        "each against its own control" if several else f"compared with {compared_name(settings)}"
    )
    title = f"Results for this feature, {against}"
    if ran.empty:
        return title
    # Over the whole table no repeat holds both, so nothing is divided by a control of its own.
    if len(raw) == len(ran) or settings.get("repeat_col") is None:
        return f"{title} (raw values)"
    but = f", but raw values for {listing(list(raw['condition']), _NAMED)}" if len(raw) else ""
    but += "" if folds else "; the change and the paired t-test on raw values"
    return f"{title} (normalised values{but})"


def _across(tests: pd.DataFrame, settings: dict[str, Any]) -> tuple[str, list[str], str]:
    """The test across repeats of each row: its column's name and cells (none when no row
    has a test for one reason, then the sentence that says it, last)."""
    unpaired = P_UNPAIRED in tests
    p = tests[P_UNPAIRED if unpaired else "p_paired"].astype(float)
    code = unpaired_code(settings)
    if p.isna().all() and not declared_unpaired(code):
        return "", [], paired_test_note(tests, code) or ""
    cells = [
        p_value(value)
        if pd.notna(value)
        else f"– ({count(n, 'repeat')})"
        if n < MIN_REPEATS and not unpaired
        else "– (not assessed)"
        for value, n in zip(p, tests["repeats"].astype(int), strict=True)
    ]
    return f"p, {'Welch' if unpaired else 'paired'} t-test", cells, ""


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
    """What the fold change divides and, without the figure's ``panels``, which say it, what the
    randomization test is worth."""
    notes = []
    if not panels and tests["d"].notna().any():
        notes.append(f"The randomization test is {EXPLORATORY_SCREEN}.")
    if apart := [c for c in tests["condition"] if c in apart_in(settings)]:
        notes.append(f"{listing(apart, _NAMED)}, {GELS_APART}.")
    if tests["paired_values"].eq("normalised").any():
        whole = settings.get("repeat_col") is None
        notes.append(
            "Fold change: the condition divided by the control"
            + ("." if whole else " of the same repeat; the geometric mean of the repeats.")
        )
    return [*notes, *([across[2]] if across[2] else [])]


def result_markup(result: ReportResult | None) -> str:
    """The table for the page, empty without a result, and the sentences under it."""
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
    notes = html.escape(" ".join(result.notes))
    return (
        '<div class="beside">'
        f'<p class="panel-title"><strong>{html.escape(result.title)}</strong></p>'
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>'
        "</table></div>" + (f'<p class="note">{notes}</p></div>' if notes else "</div>")
    )
