"""The page's figures and tables of the results (private; ``html_report``): "In short", "Did I
image enough?", "Is the difference from the control seen, and what should I add?" and the needs of
the next experiment.

The numbers are those of ``ResultAnswers`` (``report.results["answers"]``) and the words those of
``answers``: nothing is decided or calculated here.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._style import Status
from .._wording import listing
from ..sampling_unit import result_rules as rules
from ..sampling_unit.across_text import TEXT as ACROSS
from ..sampling_unit.across_text import across_parts
from ._html_card import general, text_markup
from ._html_curves import moves_figures
from ._html_data import across_data, data_buttons
from ._html_render import legend_box, legend_line
from ._html_tabs import folded_rows, tabs_html
from .answers import conditions, enough, next_time, plan, short
from .answers.words import Words, capital

# With more conditions than this, they are the table's rows and the features its columns.
CONDITIONS_ACROSS = 8
_GREEN = "yes"
_CLASS = {rules.HIGHER: "su", rules.LOWER: "sd"}


def _t(text: Any) -> str:
    return html.escape(str(text))


def controls_of(table: pd.DataFrame) -> str:
    """The control's name; "its control" when each condition has its own."""
    names = table["control"].astype(str).unique()
    return names[0] if len(names) == 1 else "its control"


def glance_table(
    words: Words,
    held: Sequence[conditions.Group],
    planned: float,
    control: str,
    *,
    full: bool = False,
) -> str:
    """ "In short": one row for each condition; ``planned``: the repeats of the next experiment;
    ``full``: every advice and the features' names, for Details."""
    first = [short.TEXT.unpaired_head] if any(conditions.unpaired(g.rows) for g in held) else []
    heads = [*first, *short.TEXT.heads[len(first) :]]
    said = [words(head, control=control) for head in heads]
    keys = ("conditions", "enough", "plan")
    head = "".join(f'<th><a href="#{k}">{_t(s)}</a></th>' for k, s in zip(keys, said, strict=True))
    body = []
    rows = [short.row(words, group, planned, full=full) for group in held]
    every, adds = plan.by_condition([add for *_, add in rows])
    for group, (differs, imaged, _), add in zip(held, rows, adds, strict=True):
        todo = "".join(f"<li>{_t(line)}</li>" for line in add)
        todo = f'<ul class="short">{todo}</ul>' if add else _t(plan.TEXT.nothing_more)
        differs = _tick(conditions.status(group.rows)) + _t(differs)
        imaged = _tick(enough.status(group.rows)) + _t(imaged)
        cells = (_t(group.name), differs, imaged, todo)
        body.append(f"<tr>{''.join(f'<td>{cell}</td>' for cell in cells)}</tr>")
    inside = f"<thead><tr><th>condition</th>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
    above = f"<p>{_t(every)}</p>" if every else ""
    return above + folded_rows(inside, len(body), "conditions", "even")


def _tick(status: Status) -> str:
    """The mark before a "yes" of "In short": nothing before another answer."""
    return f'<span aria-hidden="true">{status.marker}</span> ' if status is Status.OK else ""


def lines(said: Sequence[tuple[str, list[str]]]) -> str:
    """The answer of each condition, a line each: ``(name, its sentences)``."""
    body = [
        f"<tr><td><strong>{_t(name)}</strong></td><td>{'<br>'.join(map(_t, held))}</td></tr>"
        for name, held in said
    ]
    return folded_rows(f"<tbody>{''.join(body)}</tbody>", len(body), "conditions", "each")


def _kind(table: pd.DataFrame) -> str:
    whole = table["kind"].ne("feature")
    return "embedding" if whole.all() else "feature or embedding" if whole.any() else "feature"


def _matrix(rows: pd.DataFrame, cell: Callable[[Any], tuple[str, str]]) -> str:
    """Each feature: one row per feature and one column per condition, or the other way round
    with many conditions. ``cell`` gives a result's markup and its class."""
    named = rows.assign(_f=rows["feature"].astype(str), _c=rows["condition"].astype(str))
    features, conditions = (list(dict.fromkeys(named[c])) for c in ("_f", "_c"))
    across = len(conditions) <= max(CONDITIONS_ACROSS, len(features))
    down, right = (features, conditions) if across else (conditions, features)
    held = {(r._f, r._c) if across else (r._c, r._f): cell(r) for r in _named(named)}
    empty, kind = ("–", ""), _kind(named)
    if len(held) > 1 and len(said := set(held.values())) == 1:
        return f"<p>For every {kind} and condition: {said.pop()[0]}</p>"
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
    name = kind if across else "condition"
    inside = f"<thead><tr><th>{name}</th>{head}</tr></thead><tbody>{body}</tbody>"
    mixed = across and rows["kind"].nunique() > 1  # features and embeddings
    return folded_rows(inside, len(down), "rows" if mixed else f"{name}s", "answers")


class _Row:
    """One row of the table with its columns as attributes (``itertuples`` renames ``_f``)."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.__dict__.update(values)


def _named(rows: pd.DataFrame) -> list[Any]:
    return [_Row(values) for values in rows.to_dict("records")]


def enough_view(words: Words, answers: Any, folder: Path) -> str:
    """The figures (their files in ``folder``) and the table of "Did I image enough?", from the
    comparisons with the control."""
    table = conditions.ordered(answers.table)
    judged = table[table["imaged"] != rules.NOT_JUDGED]
    if judged.empty:
        return ""

    def cell(row: Any) -> tuple[str, str]:
        return _t(enough.answer(words, row)), _GREEN if row.imaged in enough.YES else ""

    figures, drawn, under = moves_figures(answers, judged, words, folder)
    legend = legend_box(("", "".join(drawn))) if drawn else ""
    curves = f"{general(enough.TEXT.curves)}{figures}{legend}{under}" if figures else ""
    return f"{curves}{_each(table)}{general(enough.TEXT.table)}{_matrix(table, cell)}"


def _symbol(row: Any, control: str) -> str:
    """One repeat's symbol, with its name and numbers on hover."""
    mark, css = plan.TEXT.symbols[row.shows][0], _CLASS.get(row.shows, "s0")
    if row.shows == rules.NOT_SURE and row.kind == "feature":  # an embedding has no direction
        mark += "↑" if row.difference > 0 else "↓" if row.difference < 0 else ""
    said = f"{row.repeat}: {row.shows}"
    if row.shows in (rules.HIGHER, rules.LOWER):
        said += f" than {control}"
    if np.isfinite(row.difference):
        said += f", d {row.difference:+z.2f}"
    if np.isfinite(row.low):
        said += f" ({row.low:+z.2f} to {row.high:+z.2f})"
    return f'<span class="{css}" title="{_t(said)}">{mark}</span>'


def plan_view(words: Words, answers: Any) -> tuple[str, str, dict[str, str]]:
    """The table, the Details and the general texts (``plan.texts``) of "Is the difference from the
    control seen, and what should I add?"."""
    # The conditions in the order of "In short".
    table = conditions.ordered(answers.table)
    control = controls_of(table)
    drawn = answers.repeats
    # No symbol where no repeat of the result could be judged alone.
    known = drawn["shows"].notna() & drawn["shows"].ne(rules.NOT_JUDGED)
    seen = set(zip(drawn["feature"][known], drawn["condition"][known], strict=True))
    pairs = zip(drawn["feature"], drawn["condition"], strict=True)
    drawn = drawn.loc[[pair in seen for pair in pairs]]
    marks: dict[tuple[str, str], list[str]] = {}
    for row in drawn.itertuples():
        marks.setdefault((str(row.feature), str(row.condition)), []).append(_symbol(row, control))

    adds = {(row.feature, row.condition): plan.add(words, row) for row in table.itertuples()}
    # What is added for every result is said once, above the table.
    every, left = plan.once(list(adds.values()), capital(rules.NOTHING))
    adds = dict(zip(adds, left, strict=True))

    def cell(row: Any) -> tuple[str, str]:
        key = (str(row.feature), str(row.condition))
        good = row.result == rules.REPRODUCIBLE
        fold = f" {row.change}" if good and row.change else ""
        said = (
            f"{' '.join(marks.get(key, []))} <strong>{_t(plan.result(words, row))}{fold}</strong>"
        )
        own = [_t(x) for x in adds[row.feature, row.condition]]
        add = f'<br><span class="note">{"<br>".join(own)}</span>' if own else ""
        return f"{said.strip()}{add}", _GREEN if good else ""

    legend = _plan_legend(drawn, table, control)
    symbols = general(plan.TEXT.each_repeat) if marks else ""
    symbols += general(plan.TEXT.every.format(advice=". ".join(every))) if every else ""
    return (
        f"{_each(table)}{symbols}{_matrix(table, cell)}{legend}",
        _plan_details(drawn),
        plan.texts(table),
    )


def _each(table: pd.DataFrame) -> str:
    return f"<h3>Each {_kind(table)}</h3>"


def _plan_legend(drawn: pd.DataFrame, table: pd.DataFrame, control: str) -> str:
    """The legend of the table: the order of the repeats, and the symbols and words it shows."""
    repeats = list(dict.fromkeys(str(r) for r in drawn["repeat"]))
    shown = []
    if len(repeats) > 1:
        every = drawn.groupby("condition")["repeat"].nunique().min() == len(repeats)
        order = plan.TEXT.order if every else plan.TEXT.order_own
        shown.append(legend_line("", _t(order.format(repeats=listing(repeats, 8)))))
    for key, (mark, words) in plan.TEXT.symbols.items():
        kinds = drawn.loc[drawn["shows"].eq(key), "kind"].eq("feature")
        texts = [words] if kinds.any() else []
        if not kinds.all() and (whole := plan.TEXT.whole_symbols.get(key, words)) not in texts:
            texts.append(f"For an embedding: {whole}" if texts else whole)
        if texts:
            sign = f'<span class="{_CLASS.get(key, "s0")}">{mark}</span>'
            shown.append(legend_line(sign, _t(" ".join(texts).format(control=control))))
    changes = table.loc[table["result"].eq(rules.REPRODUCIBLE), "change"]
    for start, sign, words in plan.TEXT.changes:
        if changes.str.startswith(start).any():
            shown.append(legend_line(sign, _t(words.format(control=control))))
    for column, notes, names in (
        ("result", plan.TEXT.result_notes, plan.TEXT.answers),
        ("follow", plan.TEXT.follow_notes, plan.TEXT.follow),
    ):
        for key in (key for key in notes if table[column].eq(key).any()):
            shown.append(legend_line("", _t(f"{names.get(key, capital(key))}: {notes[key]}")))
    return legend_box(("", "".join(shown))) if shown else ""


def _plan_details(repeats: pd.DataFrame) -> str:
    """Each repeat alone, one feature at a time."""
    if repeats.empty:
        return ""
    each = repeats.groupby("feature", sort=False)
    items = [(str(feature), "", _one_feature(rows)) for feature, rows in each]
    return "<h3>Each repeat alone</h3>" + tabs_html("plan", items, "Features")


def _one_feature(rows: pd.DataFrame) -> str:
    """The comparisons of one feature, a row for each condition and repeat."""
    body = "".join(
        f"<tr><td>{_t(r.condition)}</td><td>{_t(r.repeat)}</td>"
        f"<td>{r.fields} vs {r.control_fields}</td><td>{_t(_range(r))}</td>"
        f"<td>{_t(capital(r.shows))}{_t(' The wells differ too much.' if r.wells_differ else '')}"
        "</td></tr>"
        for r in rows.itertuples()
    )
    head = "".join(f"<th>{title}</th>" for title in plan.TEXT.one_feature_heads)
    inside = f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody>"
    return folded_rows(inside, len(rows), "rows", "")


def _range(row: Any) -> str:
    if not np.isfinite(row.difference):
        return "–"
    ends = f" ({row.low:+z.2f} to {row.high:+z.2f})" if np.isfinite(row.low) else ""
    return f"{row.difference:+z.2f}{ends}"


def next_table(words: Words, needs: pd.DataFrame, table: pd.DataFrame | None = None) -> str:
    """What the next experiment needs for each aim (``answers.next``)."""
    body = []
    for goal, meaning, held in next_time.aims(words, needs, table):
        need, have = ("<br>".join(_t(x) for x in dict.fromkeys(side)) for side in zip(*held))
        body.append(
            f'<tr><td><strong>{_t(goal)}</strong><span class="note">{_t(meaning)}</span></td>'
            f"<td>{need}</td><td>{have}</td></tr>"
        )
    if not body:
        return ""
    head = "".join(f"<th>{title}</th>" for title in next_time.TEXT.aim_heads)
    return (
        f'<div class="table-wrap"><table class="care"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def across_block(contrast: Any, figures: Path, setup: Any) -> tuple[str, bool]:
    """The comparisons across experiments of several controls and the ``contrast`` table (owner,
    2026-10-05), its CSV files in ``figures``, and whether any could be tested."""
    across = across_parts(contrast, indent=0) if contrast is not None else []
    if not across:
        return "", False
    held = [contrast.across, contrast.settings.get("across_features")]
    tested = any(rows["status"].eq("ok").any() for rows in held if rows is not None and len(rows))
    buttons = data_buttons(across_data(contrast, figures, setup))
    title = ACROSS["title"]
    said = f"<h3>{title}</h3>{general(conditions.TEXT.across)}"
    said += text_markup(capital("\n".join(across).removeprefix(f"{title}: ")))
    return said + (f'<p class="tools">{buttons}</p>' if buttons else ""), tested
