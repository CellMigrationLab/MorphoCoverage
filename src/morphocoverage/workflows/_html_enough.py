"""The Details of "Did I image enough?" on the HTML page (private; ``html_report``): how it is
calculated, how precise each well's own mean is, the declared rare phenotype and fingerprint.
The answer itself is ``_html_answers``.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._rule_tallies import rule_tallies
from .._style import low_to_high
from .._wording import count, percent_fine, plural, rate
from ..metadata import REPEAT_COLUMN
from ..retrospective.report_status import group_word
from ..sampling_unit import result_rules as rules
from ..sampling_unit.contrast_sampling import MIN_FIELDS
from ..sampling_unit.repeat_plan_text import field_words
from ..sufficiency_short import met_where
from ._html_answers import folded_rows, in_order
from ._html_enough_targets import _targets
from ._html_tabs import tabs_html


def repeats_seen(contrast: Any) -> int:
    """The most biological repeats any condition is compared with the control in."""
    rows = getattr(contrast, "table", None)
    if rows is None or rows.empty or REPEAT_COLUMN not in rows:
        return 0
    return int(rows.groupby("condition")[REPEAT_COLUMN].nunique().max())


def _needed(rows: pd.DataFrame, fields: str) -> str:
    """The fields of the well that needs most for a precise mean (``_precision_now``)."""
    judged = rows[rows["error"].notna() & (rows["filled"] >= MIN_FIELDS)]
    wanted = judged["needs"].dropna()
    if not len(judged):
        return f"not calculated: fewer than {MIN_FIELDS} {fields}"
    if not len(wanted):
        return "enough now"
    known = wanted[np.isfinite(wanted)]
    return "too many" if len(known) < len(wanted) else f"{known.max():.0f}"


def precise_table(now: Any, ranked: Sequence[str], word: str, fields: str) -> str:
    """How precise the mean of each feature is in each well (``word``: the well), one row per
    feature: the numbers of ``report.results["precision_now"]``."""
    if now is None or not len(now):
        return ""
    body = []
    for feature, rows in in_order(now, ranked).groupby("feature", sort=False):
        known = rows["error"].dropna()
        judged = rows[rows["error"].notna() & (rows["filled"] >= MIN_FIELDS)]
        low_high = [percent_fine(e) for e in (known.min(), known.max())] if len(known) else []
        cells = (
            str(feature),
            f"{int(judged['needs'].isna().sum())} of {len(rows)}",
            low_to_high(*low_high) if low_high else "–",
            _needed(rows, fields),
        )
        body.append(f"<tr>{''.join(f'<td>{html.escape(c)}</td>' for c in cells)}</tr>")
    heads = (
        "feature",
        f"{plural(word)} with a precise mean",
        "error of the mean now",
        f"{fields} needed in the {word} that needs most",
    )
    head = "".join(f"<th>{html.escape(h)}</th>" for h in heads)
    inside = f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
    return folded_rows(inside, len(body), "features")


def _precise(result: Any, ranked: Sequence[str], word: str, fields: str) -> str:
    """The table of the precise means and what precise means here."""
    now = result.results.get("precision_now")
    table = precise_table(now, ranked, word, fields)
    if not table:
        return ""
    target = rate(now["target"].iloc[0])
    said = (
        f"A mean is precise when its error is at most {target}, also at the upper limit of that "
        f"error, counting {fields}. The numbers of {fields} are a guide: they assume that more "
        f"{fields} vary as these do."
    )
    return f"<p>{html.escape(said)}</p>{table}"


def _calculated(table: pd.DataFrame) -> str:
    """How far a result moves, in words."""
    few = int(table["repeats"].max()) < rules.PLANNED_REPEATS
    said = [
        "In each draw, whole fields are taken at random inside each well. The same field can be "
        + "taken again. The difference from the control is calculated in each repeat, divided by "
        + "the SD of the cells of both conditions (as in Cohen's d), and averaged over the "
        + "repeats. The number in the table is half the width of the middle 95% of these "
        + "differences.",
        f"The limits ({rules.STABLE_SD:g} SD, or a fifth of the difference) are a choice. "
        + "“Close to the limit”: less than 10% away from it. A new calculation could give the "
        + "other answer.",
    ]
    if few:
        said.append(
            f"With fewer than {rules.PLANNED_REPEATS} repeats, the number is the one expected "
            f"with {rules.PLANNED_REPEATS} repeats like yours."
        )
    return "<h3>How it is calculated</h3>" + "".join(f"<p>{html.escape(s)}</p>" for s in said)


def _wells_warning(table: pd.DataFrame) -> list[str]:
    """That few wells cannot say whether other wells would differ."""
    wells = int(table["wells"].min())
    if not 0 < wells < 3:
        return []
    return [
        (
            f"With only {count(wells, 'well')} for each condition in a repeat, the report cannot "
            "judge whether other wells would differ."
        )
    ]


def enough_details(
    result: Any, ranked: Sequence[str], annotate: Callable[[str], str]
) -> tuple[str, int]:
    """The Details of the card and how many warnings they hold. Without a comparison with the
    control the precise means are the card's own answer (``precise_view``) and not repeated."""
    answers = result.results.get("answers")
    table = answers.table if answers is not None else pd.DataFrame()
    judged = table[table["imaged"].ne(rules.NOT_JUDGED)] if len(table) else table
    contrast = result.results.get("contrast")
    word = group_word(result.results.get("sufficiency"))
    field, fields = field_words(contrast) if contrast is not None else ("field", "fields")
    warned = _wells_warning(judged) if len(judged) else []
    if answers is not None and answers.settings.get("sampled") == "fields":
        warned.append(
            f"Count {fields}, not cells, to decide that a {word} is done. Cells in one {field} "
            "are often alike."
        )
    parts = [f"<p>⚠️ {html.escape(text)}</p>" for text in warned]
    if len(judged):
        parts.append(_calculated(judged))
    fielded = answers is None or answers.settings.get("sampled") != "single values"
    if len(table) and fielded and (precise := _precise(result, ranked, word, fields)):
        question = "This is another question. You do not need it to see a difference."
        parts.append(f"<h3>Precise mean of each {html.escape(word)}</h3><p>{question}</p>{precise}")
    lines, tabs = _targets(result, word, field)
    if tabs:
        said = "".join(f"<p>{html.escape(line)}</p>" for line in lines)
        shown = tabs_html("enough", tabs, "Declared targets") if len(tabs) > 1 else tabs[0][2]
        parts.append(f"<h3>What you declared to look for</h3>{said}{shown}")
    if len(table):  # without a comparison the card gives every rule
        parts.append(_new_kinds(result.results.get("sufficiency"), word))
    return annotate("".join(parts)), len(warned)


def _new_kinds(sufficiency: Any, word: str) -> str:
    """Where later fields still brought new kinds of cells, when the setup says what is new."""
    told = [
        f"<li>{html.escape(t['label'])}: the rule {html.escape(met_where(t, word))}.</li>"
        for t in (rule_tallies(sufficiency) if sufficiency else [])
        if t["label"].startswith("nothing new")
    ]
    return f"<h3>New kinds of cells</h3><ul>{''.join(told)}</ul>" if told else ""


def precise_view(result: Any, ranked: Sequence[str]) -> str:
    """The precise means as the card's own table, for a report without a control."""
    return _precise(result, ranked, group_word(result.results.get("sufficiency")), "fields")


__all__ = ["enough_details", "precise_table", "precise_view", "repeats_seen"]
