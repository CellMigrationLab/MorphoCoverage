"""The page's answers for each feature and condition (private; ``html_report``): "In short",
"Did I image enough?" and "Is the difference from the control seen, and what should I add?".

Every word and number is read from ``ResultAnswers`` (``report.results["answers"]``): nothing is
decided or calculated here. The words of its columns are those of ``sampling_unit.result_rules``.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._style import Status
from .._wording import change, count, listing
from ..sampling_unit import result_rules as rules
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ._html_curves import moves_figures
from ._html_render import legend_box, legend_line
from ._html_tabs import tabs_html

# The rows of a table shown before "Show all" (the style hides the others).
FIRST_ROWS = 20
# With more conditions than this, they are the table's rows and the features its columns.
CONDITIONS_ACROSS = 8
_GREEN = "yes"
# The answers of ``imaged`` that say yes.
_YES = (rules.ENOUGH, rules.WELLS_UNKNOWN)
# The words of ``ResultAnswers`` that ``result_rules`` does not name.
WHOLE_TABLE = "whole table"
_SYMBOLS = {
    rules.HIGHER: ("▲", "su", "Higher than {control}."),
    rules.LOWER: ("▼", "sd", "Lower than {control}."),
    rules.ALMOST_NONE: ("○", "s0", f"Almost no difference (below {rules.STABLE_SD:g} SD)."),
    rules.NOT_SURE: ("?", "s0", "Not sure."),
    rules.NOT_JUDGED: ("–", "s0", "Not judged: too few fields in this repeat."),
}
# A whole table has no high or low values: it shifts the way the other repeats do, or not.
_WHOLE = {
    rules.HIGHER: "Shifted away from {control}, in the direction of the other repeats.",
    rules.LOWER: "Shifted away from {control}, against the direction of the other repeats.",
}
STABLE = (
    f"with other fields, the result would move by {rules.STABLE_SD:g} SD or less, or by a fifth of "
    "the difference or less"
)


def _t(text: Any) -> str:
    return html.escape(str(text))


def _first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _why(reason: Any) -> str:
    """A reason in short: what comes before its explanation."""
    return str(reason).split(": ")[0]


def controls_of(table: pd.DataFrame) -> str:
    """The control's name; "the control" when each condition has its own."""
    names = table["control"].astype(str).unique()
    return names[0] if len(names) == 1 else "the control"


def _things(rows: pd.DataFrame) -> str:
    """What the rows are, counted: ``14 features``, ``2 feature tables``."""
    whole = rows["kind"].eq(WHOLE_TABLE)
    words = [
        count(int(n), word)
        for n, word in ((int((~whole).sum()), "feature"), (int(whole.sum()), "whole table"))
        if n
    ]
    return " and ".join(words)


def _span(values: pd.Series) -> str:
    """The numbers of repeats to add: ``+3``, ``+3 or +4``, ``+3 to +8``."""
    known = sorted({int(v) for v in values if np.isfinite(v)})
    if not known:
        return ""
    if len(known) == 1:
        return f" (+{known[0]})"
    joined = "or" if known[-1] - known[0] == 1 else "to"
    return f" (+{known[0]} {joined} +{known[-1]})"


def advice_line(rows: pd.DataFrame) -> str:
    """What to add for the results ``rows`` of one condition, in a line."""
    advice = rows["advice"].str.split("; ")
    if int(rows["repeats"].max()) < MIN_REPEATS:
        follow = rows[rows["follow_first"]]
        first = listing([str(f) for f in follow["feature"]], 3) if len(follow) else ""
        said = [f"Repeats: at least {MIN_REPEATS} in all."]
        more = rows[advice.map(lambda a: rules.MORE_FIELDS in a)]
        said += [f"More fields for {len(more)}."] if len(more) else []
        return " ".join([*said, *([f"Follow first: {first}."] if first else [])])
    said = []
    for what, words in (
        (rules.MORE_FIELDS, "More fields for {n}."),
        (rules.MORE_REPEATS, "More repeats for {n}{span}."),
        (rules.MORE_WELLS, "More wells for {n}."),
        (rules.CHECK_REPEATS, "Check why the repeats differ for {n}."),
    ):
        own = rows[advice.map(lambda a, what=what: what in a)]
        if len(own):
            span = _span(own["more_repeats"]) if what == rules.MORE_REPEATS else ""
            said.append(words.format(n=len(own), span=span))
    for what in (rules.FIVE_FIELDS, rules.CONTROL_TOO):
        if advice.map(lambda a, what=what: what in a).any():
            said.append(f"{_first(what)}.")
    return " ".join(said) or "Nothing to add."


def _imaged_line(rows: pd.DataFrame) -> str:
    """How many results of ``rows`` were imaged enough, or why it is not judged."""
    judged = rows[rows["imaged"] != rules.NOT_JUDGED]
    if judged.empty:
        why = listing(list(dict.fromkeys(_why(r) for r in rows["imaged_reason"] if r)), 2)
        return f"Not judged{f': {why}' if why else ''}."
    yes = judged["imaged"].isin(_YES)
    said = f"Yes for {int(yes.sum())} of {len(rows)}."
    if judged["imaged"].eq(rules.WELLS_UNKNOWN).any():
        said += " Only one well: other wells are not known."
    return said


def _result_line(rows: pd.DataFrame) -> str:
    """The results of one condition that are reproducible."""
    repeats = int(rows["repeats"].max())
    if rows["result"].eq(rules.CANNOT_TEST).all():
        return "Cannot be tested: the control is in other repeats."
    if repeats < MIN_REPEATS:
        return f"Not known with {count(repeats, 'repeat')}."
    yes = int(rows["result"].eq(rules.REPRODUCIBLE).sum())
    return f"{yes} of {_things(rows)}"


def glance_table(answers: Any) -> str:
    """ "In short": one row for each condition."""
    control = _t(controls_of(answers.table))
    heads = (
        ("conditions", f"Reproducible difference from {control}?"),
        ("enough", "Imaged enough?"),
        ("plan", "What should I add?"),
    )
    head = "".join(f'<th><a href="#{key}">{said}</a></th>' for key, said in heads)
    body = [
        f"<tr><td>{_t(name)}</td><td>{_t(_result_line(rows))}</td>"
        f"<td><strong>{_t(_imaged_line(rows))}</strong></td><td>{_t(advice_line(rows))}</td></tr>"
        for name, rows in answers.table.groupby("condition", sort=False)
    ]
    return folded_rows(
        f"<thead><tr><th>condition</th>{head}</tr></thead><tbody>{''.join(body)}</tbody>",
        len(body),
        "conditions",
    )


def folded_rows(inside: str, rows: int, name: str, kind: str = "wrapped") -> str:
    """A table (``inside``: its head and body); a long one shows its first rows and a button."""
    table = f'<div class="table-wrap"><table class="sortable {kind}">{inside}</table></div>'
    if rows <= FIRST_ROWS:
        return table
    return (
        f'<div class="long-table">{table}<button type="button" class="show-all" '
        f'data-rows="{FIRST_ROWS}" aria-expanded="false">Show all {rows} {name}</button></div>'
    )


def _matrix(rows: pd.DataFrame, cell: Callable[[Any], tuple[str, str]]) -> str:
    """Each feature: one row per feature and one column per condition, or the other way round
    with many conditions. ``cell`` gives a result's markup and its class."""
    named = rows.assign(_f=rows["feature"].astype(str), _c=rows["condition"].astype(str))
    features, conditions = (list(dict.fromkeys(named[c])) for c in ("_f", "_c"))
    across = len(conditions) <= max(CONDITIONS_ACROSS, len(features))
    down, right = (features, conditions) if across else (conditions, features)
    held = {(r._f, r._c) if across else (r._c, r._f): cell(r) for r in _named(named)}
    empty = ("–", "")
    body = "".join(
        f"<tr><td>{_t(a)}</td>"
        + "".join(
            f'<td class="{held.get((a, b), empty)[1]}">{held.get((a, b), empty)[0]}</td>'
            for b in right
        )
        + "</tr>"
        for a in down
    )
    head = "".join(f"<th>{_t(b)}</th>" for b in right)
    name = "feature" if across else "condition"
    inside = f"<thead><tr><th>{name}</th>{head}</tr></thead><tbody>{body}</tbody>"
    return folded_rows(inside, len(down), f"{name}s", "answers")


class _Row:
    """One row of the table with its columns as attributes (``itertuples`` renames ``_f``)."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.__dict__.update(values)


def _named(rows: pd.DataFrame) -> list[Any]:
    return [_Row(values) for values in rows.to_dict("records")]


def _sd(value: float) -> str:
    return f"{value:.2f} SD"


def _imaged_cell(row: Any) -> tuple[str, str]:
    """ "Did I image enough?" of one result: the answer and how far it moves."""
    moves = f" ± {_sd(row.moves_by_expected)}." if np.isfinite(row.moves_by_expected) else ""
    close = " Close to the limit." if row.close_to_limit else ""
    if row.imaged == rules.NOT_JUDGED:
        return f"Not judged{f': {_t(_why(row.imaged_reason))}' if row.imaged_reason else ''}.", ""
    if row.imaged == rules.ENOUGH:
        return f"<strong>Yes.</strong>{moves}{close}", _GREEN
    if row.imaged == rules.WELLS_UNKNOWN:
        return f"<strong>Yes</strong>, but only one well.{moves}{close}", _GREEN
    needs = row.fields_needed
    more = (
        f" About {needs:.0f} fields in each well."
        if np.isfinite(needs)
        else " More than 4 times the fields."
    )
    if row.imaged == rules.SIZE_UNCERTAIN:
        return f"The difference is clear. Its exact size is uncertain.{moves}{more}", ""
    return f"<strong>No.</strong>{moves}{more}", ""


# The chip of "Did I image enough?" by its status.
ENOUGH_WORDS = {
    Status.OK: "Enough",
    Status.CAUTION: "Not for all",
    Status.NOT_ASSESSED: "Not judged",
}


def enough_status(answers: Any) -> Status:
    """Whether every result was imaged enough, not all of them, or none can be judged."""
    imaged = answers.table["imaged"]
    if imaged.eq(rules.NOT_JUDGED).all():
        return Status.NOT_ASSESSED
    return Status.OK if imaged.isin(_YES).all() else Status.CAUTION


def enough_parts(answers: Any, ranked: Sequence[str]) -> tuple[str, str]:
    """The answer and the figures of "Did I image enough?", from the comparisons with the
    control; ``ranked``: the features in the order of the page."""
    table = in_order(answers.table, ranked)
    judged = table[table["imaged"] != rules.NOT_JUDGED]
    if judged.empty:
        return _t(_imaged_line(table)), ""
    control = controls_of(table)
    yes = int(judged["imaged"].isin(_YES).sum())
    few = int(table["repeats"].max()) < MIN_REPEATS
    planned = f" Judged for {MIN_REPEATS} repeats like yours." if few else ""
    lines = [f"<strong>Yes for {yes} of {len(table)} results.</strong> Stable: {STABLE}.{planned}"]
    groups = list(table.groupby("condition", sort=False))
    if len(groups) <= CONDITIONS_ACROSS and len(groups) > 1:
        lines += [f"{_t(name)}: {_t(_imaged_line(rows))}" for name, rows in groups]
    figures, drawn = moves_figures(answers, judged)
    held = int(table["repeats"].max())
    mean = f" (mean of the {count(held, 'repeat')})" if held > 1 else ""
    legend = (
        [
            legend_line(
                "↑",
                f"How much the difference from {_t(control)}{mean} moves when fields are drawn "
                "again at random. Lower is better.",
            ),
            *drawn,
        ]
        if figures
        else []
    )
    legend.append(
        legend_line("±", "In the table: how much the result moves with the fields that you have.")
    )
    question = "How much would my result change with other fields?"
    view = figures + legend_box((question, "".join(legend)))
    return "<br>".join(lines), view + _each(table) + _matrix(table, _imaged_cell)


def in_order(table: pd.DataFrame, ranked: Sequence[str]) -> pd.DataFrame:
    """``table`` with its features in the page's order (``ranked`` first)."""
    place = {str(name): i for i, name in enumerate(ranked)}
    keys = [place.get(str(f), len(place)) for f in table["feature"]]
    return table.assign(_at=keys).sort_values("_at", kind="stable").drop(columns="_at")


def _symbol(row: Any, control: str) -> str:
    """One repeat's symbol, with its name and numbers on hover."""
    mark, css, _ = _SYMBOLS[row.shows]
    said = f"{row.repeat}: {row.shows}"
    if row.shows in (rules.HIGHER, rules.LOWER):
        said += f" than {control}"
    if np.isfinite(row.difference):
        said += f", d {row.difference:+.2f}"
    if np.isfinite(row.low):
        said += f" ({row.low:+.2f} to {row.high:+.2f})"
    return f'<span class="{css}" title="{_t(said)}">{mark}</span>'


def _advice_words(row: Any) -> list[str]:
    """What to add for one result, the first advice first."""
    words = []
    for what in row.advice.split("; "):
        if what == rules.MORE_REPEATS and row.repeats_guide:
            words.append(f"More repeats: {row.repeats_guide} in all")
        elif what == rules.MORE_REPEATS and np.isfinite(row.more_repeats):
            words.append(f"More repeats: +{row.more_repeats:.0f}")
        elif what == rules.MORE_FIELDS and np.isfinite(row.fields_needed):
            words.append(f"More fields: about {row.fields_needed:.0f} in each well")
        elif what == rules.RULED_OUT:
            words.append(f"Nothing: {rules.LARGE_SD:g} SD or more is ruled out")
        else:
            words.append(_first(what))
    return [*words, _first(row.follow)] if row.follow else words


def _result_words(row: Any, folds: dict[tuple[str, str], str]) -> tuple[str, str]:
    """The result of one feature and condition, and its class."""
    if row.result == rules.REPRODUCIBLE:
        fold = folds.get((str(row.feature), str(row.condition)), "")
        return f"<strong>Reproducible{f' {fold}' if fold else ''}</strong>", _GREEN
    if row.result == rules.SEEN:
        alone = row.repeats_judged == 1
        return "Seen" if alone else f"Seen in {row.seen} of {row.repeats_judged}", ""
    return _t(_first(row.result)), ""


def fold_changes(discovery: Any) -> dict[tuple[str, str], str]:
    """Each feature and condition's change against the control, as the paired test compares it."""
    tests = getattr(discovery, "tests", None)
    if tests is None or "change" not in tests:
        return {}
    return {
        (str(r.feature), str(r.condition)): change(r.change, r.paired_values)
        for r in tests.itertuples()
        if pd.notna(r.change)
    }


def plan_parts(
    answers: Any, ranked: Sequence[str], folds: dict[tuple[str, str], str]
) -> tuple[str, str, str]:
    """The answer, the table and the Details of "Is the difference from the control seen, and
    what should I add?"."""
    table = in_order(answers.table, ranked)
    control = controls_of(table)
    groups = list(table.groupby("condition", sort=False))
    if len(groups) <= CONDITIONS_ACROSS:
        lines = []
        for name, rows in groups:
            said = _result_line(rows)
            known = " of " in said
            said = f"reproducible for {said}." if known else _first(said)
            lines.append(f"{_t(name)}: <strong>{_t(said)}</strong> {_t(advice_line(rows))}")
        answer = "<br>".join(lines)
    else:
        yes = int(table["result"].eq(rules.REPRODUCIBLE).sum())
        answer = f"<strong>Reproducible: {yes} of {len(table)} results.</strong>"
    marks: dict[tuple[str, str], list[str]] = {}
    drawn = answers.repeats
    drawn = drawn[drawn["shows"].ne(rules.NOT_JUDGED).any() & drawn["shows"].notna()]
    for row in drawn.itertuples():
        marks.setdefault((str(row.feature), str(row.condition)), []).append(_symbol(row, control))

    def cell(row: Any) -> tuple[str, str]:
        said, css = _result_words(row, folds)
        shown = " ".join(marks.get((str(row.feature), str(row.condition)), []))
        add = "<br>".join(_t(words) for words in _advice_words(row))
        strong = "add" if any(w.startswith("More ") for w in _advice_words(row)) else "note"
        shown = f"{shown} &nbsp;" if shown else ""
        return f'{shown}{said}<br><span class="{strong}">{add}</span>', css

    legend = _plan_legend(drawn, table, control, bool(folds))
    return answer, f"{_each(table)}{_matrix(table, cell)}{legend}", _plan_details(table, drawn)


def _each(table: pd.DataFrame) -> str:
    whole = table["kind"].eq(WHOLE_TABLE).all()
    return f"<h3>Each {'whole table' if whole else 'feature'}</h3>"


def _plan_legend(drawn: pd.DataFrame, table: pd.DataFrame, control: str, folds: bool) -> str:
    """The legend of the table: only the symbols, results and advice that it shows."""
    repeats = list(dict.fromkeys(str(r) for r in drawn["repeat"]))
    order = f"One symbol for each repeat, in this order: {listing(repeats, 8)}."
    shown = [legend_line("", _t(order))] if len(repeats) > 1 else []
    for key, (mark, css, words) in _SYMBOLS.items():
        if drawn["shows"].eq(key).any():
            sign = f'<span class="{css}">{mark}</span>'
            if table["kind"].eq(WHOLE_TABLE).all():
                words = _WHOLE.get(key, words)
            shown.append(legend_line(sign, _t(words.format(control=control))))
    held = set(table["result"])
    n = int(table["repeats"].max())
    results = {
        rules.REPRODUCIBLE: f"<strong>Reproducible:</strong> the paired t-test on the {n} repeats "
        "gives adjusted p ≤ 0.05. This is possible even when no single repeat shows the "
        "difference, if it is almost the same each time.",
        rules.DISAGREE: "<strong>The repeats disagree:</strong> two repeats contradict each other. "
        "For example, higher in one and lower in another, or seen in one and almost absent in "
        "another.",
        rules.SEEN: f"<strong>Seen in N of {n}:</strong> N repeats show the difference. It is not "
        "reproducible yet.",
        rules.NOT_REPRODUCIBLE: "<strong>Not reproducible:</strong> the test on the repeats gives "
        "adjusted p above 0.05. One repeat alone cannot be judged here.",
        rules.CANNOT_TEST: "<strong>Cannot be tested:</strong> the control is in other repeats "
        "only.",
    }
    said = "".join(legend_line("", words) for key, words in results.items() if key in held)
    if rules.REPRODUCIBLE in held and folds:
        said += legend_line("×", f"Mean of the condition, divided by the mean of {_t(control)}.")
    given = set("; ".join(table["advice"]).split("; "))
    adds = {
        rules.MORE_FIELDS: "<strong>More fields in each well:</strong> with other fields, the "
        "result would change too much.",
        rules.MORE_REPEATS: "<strong>More repeats, + number:</strong> calculated for repeats like "
        "yours. More wells could lower the number."
        if n >= MIN_REPEATS
        else f"<strong>More repeats:</strong> at least {MIN_REPEATS} are needed to call a "
        "difference reproducible. The number is a rough guide.",
        rules.MORE_WELLS: "<strong>More wells:</strong> the wells differ too much to tell. How "
        "many wells is not calculated. A feature can need more wells and more repeats.",
        rules.CHECK_REPEATS: "<strong>Check why the repeats differ:</strong> the effect changes "
        "between repeats. First find the reason, then add repeats.",
        rules.RULED_OUT: f"<strong>{rules.LARGE_SD:g} SD or more is ruled out:</strong> a "
        "difference of this size does not fit your data. This is also possible when some repeats "
        "show a smaller difference.",
    }
    add = "".join(legend_line("", words) for key, words in adds.items() if key in given)
    if table["follow"].astype(bool).any():
        add += legend_line(
            "",
            "<strong>Follow first:</strong> the results to look at first in the next repeats, by "
            "their size and by how sure they are.",
        )
    sections = [
        ("What does each repeat show?", "".join(shown)),
        ("What is the result?", said),
        ("What should I add?", add),
    ]
    return legend_box(*[(q, lines) for q, lines in sections if lines])


def _plan_details(table: pd.DataFrame, repeats: pd.DataFrame) -> str:
    """Each repeat alone, one feature at a time, and what the numbers of repeats take for
    granted."""
    said = ["Each new repeat needs its own control and at least as many fields as now."]
    n = int(table["repeats"].max())
    if 1 < n <= 5:
        said.append(
            f"With {n} repeats, the same direction also comes by chance: in 1 of "
            f"{2 ** (n - 1)} features without any difference."
        )
    if np.isfinite(table["more_repeats"]).any():
        said.append(
            "The numbers of repeats are only a guide. They assume that the next repeats show the "
            "same difference and the same variation."
        )
    lines = f"<p>{_t(' '.join(said))}</p>"
    if repeats.empty:
        return lines
    counts = repeats["shows"].value_counts()
    held = "".join(f"<li>{_t(_first(k))}: {counts[k]}</li>" for k in _SYMBOLS if k in counts)
    whole = f"All {len(repeats)} comparisons (one feature, one condition, one repeat):"
    items = [
        (str(feature), "", _one_feature(rows))
        for feature, rows in in_order(repeats, list(table["feature"])).groupby(
            "feature", sort=False
        )
    ]
    return (
        f"{lines}<h3>Each repeat alone</h3><p>{whole}</p><ul>{held}</ul>"
        "<h3>One feature at a time</h3><p>Each row is one condition in one repeat, looked at "
        "alone. When the 95% range of Cohen's d includes 0, the difference is not seen in that "
        "repeat.</p>" + tabs_html("plan", items, "Features")
    )


def _one_feature(rows: pd.DataFrame) -> str:
    """The comparisons of one feature, a row for each condition and repeat."""
    body = "".join(
        f"<tr><td>{_t(r.condition)}</td><td>{_t(r.repeat)}</td>"
        f"<td>{r.fields} vs {r.control_fields}</td><td>{_t(_range(r))}</td>"
        f"<td>{_t(_first(r.shows))}{_t(' The wells differ too much.' if r.wells_differ else '')}"
        "</td></tr>"
        for r in rows.itertuples()
    )
    inside = (
        "<thead><tr><th>condition</th><th>repeat</th><th>fields (condition vs control)</th>"
        f"<th>Cohen's d (95% range)</th><th>what this repeat shows</th></tr></thead><tbody>{body}"
        "</tbody>"
    )
    return folded_rows(inside, len(rows), "rows", "")


def _range(row: Any) -> str:
    if not np.isfinite(row.difference):
        return "–"
    ends = f" ({row.low:+.2f} to {row.high:+.2f})" if np.isfinite(row.low) else ""
    return f"{row.difference:+.2f}{ends}"


__all__ = [
    "advice_line",
    "enough_parts",
    "fold_changes",
    "glance_table",
    "plan_parts",
]
