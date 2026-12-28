"""The Details of "Did I image enough?" on the HTML page (private; ``html_report``): how it is
calculated, how precise each well's own mean is, the declared rare phenotype and fingerprint.
The answer itself is ``_html_answers``.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._style import low_to_high
from .._wording import percent_fine, plural, rate
from ..retrospective.report_status import group_word
from ..sampling_unit import result_rules as rules
from ..sampling_unit.contrast_sampling import MIN_FIELDS
from ..sampling_unit.repeat_plan_text import field_words
from ._html_answers import in_order
from ._html_enough_targets import _targets
from ._html_tabs import folded_rows, tabs_html
from .answers.words import Words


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


HOW = (
    (
        "In each draw, whole fields are taken at random inside each well. The same field can be "
        "taken again. The difference from the control is calculated in each repeat, divided by the "
        "SD of the {many} of both conditions (as in Cohen's d), and averaged over the repeats. The "
        "number in the table is half the width of the middle 95% of these differences."
    ),
    (
        f"The limits ({rules.STABLE_SD:g} SD, or {rules.SHARE_WORDS} of the difference) are a "
        f"choice. “Close to the limit”: less than {rules.NEAR:.0%} away from it. A new "
        "calculation could give the other answer."
    ),
    (
        f"With fewer than {rules.PLANNED_REPEATS} repeats, the number is the one expected with "
        f"{rules.PLANNED_REPEATS} repeats like yours."
    ),
)


def enough_details(result: Any, ranked: Sequence[str], words: Words) -> str:
    """The Details of the card: how it is calculated, the precise mean of each well (without a
    comparison the card's own table, ``precise_view``) and the declared targets."""
    answers = result.results.get("answers")
    word, parts = group_word(result.results.get("sufficiency")), []
    if words.fields and answers is not None and len(answers.table):
        said = "".join(f"<p>{html.escape(words(line))}</p>" for line in HOW)
        parts.append(f"<h3>How it is calculated</h3>{said}")
        if precise := precise_view(result, ranked, words):
            question = "This is another question. You do not need it to see a difference."
            parts.append(f"<h3>Precise mean of each {word}</h3><p>{question}</p>{precise}")
    _, tabs = _targets(result, word, _field(result))
    if tabs:
        shown = tabs_html("enough", tabs, "Declared targets") if len(tabs) > 1 else tabs[0][2]
        parts.append(f"<h3>What you declared to look for</h3>{shown}")
    return "".join(parts)


def _field(result: Any) -> str:
    contrast = result.results.get("contrast")
    return field_words(contrast)[0] if contrast is not None else "field"


def declared_targets(result: Any) -> str:
    """A line for each declared target (a rare phenotype, a fingerprint), in markup."""
    lines, _ = _targets(result, group_word(result.results.get("sufficiency")), _field(result))
    return "".join(f"<p>{html.escape(line)}</p>" for line in lines)


def precise_view(result: Any, ranked: Sequence[str], words: Words) -> str:
    """How precise the mean of each feature is in each well; empty without fields."""
    now = result.results.get("precision_now")
    if not words.fields:
        return ""
    word = group_word(result.results.get("sufficiency"))
    table = precise_table(now, ranked, word, "fields")
    if not table:
        return ""
    said = (
        f"A mean is precise when its error is at most {rate(now['target'].iloc[0])}, also at the "
        "upper limit of that error, counting fields. The numbers of fields are a guide: they "
        "assume that more fields vary as these do."
    )
    return f"<p>{html.escape(said)}</p>{table}"
