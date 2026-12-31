"""The Details of "Did I image enough?" on the HTML page (private; ``html_report``): how it is
calculated, how precise each well's own mean is, the declared rare phenotype and fingerprint.
The answer itself is ``_html_answers``.
"""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd

from .._style import low_to_high
from .._wording import percent_fine, plural, rate
from ..sampling_unit._text_bank import section
from ..sampling_unit.contrast_sampling import MIN_FIELDS
from ..sampling_unit.experiment_needs import PreciseWells, precise_wells
from ..sampling_unit.repeat_plan_text import field_words
from ..strategies._averaging_cv import BOUND_FIELDS
from ._html_enough_targets import _targets
from ._html_tabs import folded_rows, tabs_html
from .answers.enough import TEXT
from .answers.next_time import most, unit
from .answers.words import Words


def _needed(wells: PreciseWells, fields: str) -> str:
    """The fields of the well that needs most for a precise mean."""
    if not wells.judged:
        return f"not calculated: fewer than {MIN_FIELDS} {fields}"
    return "enough now" if np.isnan(wells.most) else most(wells.most).removeprefix("about ")


def _precise(rows: pd.DataFrame, met: int, fields: str) -> str:
    """How many wells of one feature have a precise mean, and how many could not be judged."""
    unknown = int((~(rows["filled"] >= BOUND_FIELDS)).sum())
    few = TEXT.not_judged.format(fields=BOUND_FIELDS).replace("fields", fields)
    if unknown == len(rows):
        return few
    return f"{met} of {len(rows)}" + (f" ({unknown} {few})" if unknown else "")


def precise_table(now: Any, word: str, fields: str) -> str:
    """How precise the mean of each feature is in each well (``word``: the well), one row per
    feature: the numbers of ``report.results["precision_now"]``."""
    if now is None or not len(now):
        return ""
    body = []
    for feature, rows in now.groupby("feature", sort=False):
        known = rows["error"].dropna()
        wells = precise_wells(rows)
        low_high = [percent_fine(e) for e in (known.min(), known.max())] if len(known) else []
        cells = (
            str(feature),
            _precise(rows, wells.met, fields),
            low_to_high(*low_high) if low_high else "–",
            _needed(wells, fields),
        )
        body.append(f"<tr>{''.join(f'<td>{html.escape(c)}</td>' for c in cells)}</tr>")
    named = {"wells": plural(word), "well": word, "fields": fields}
    head = "".join(f"<th>{html.escape(h.format(**named))}</th>" for h in TEXT.precise_heads)
    inside = f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
    return folded_rows(inside, len(body), "features")


def enough_details(result: Any, words: Words) -> str:
    """The Details of the card: how it is calculated, the precise mean of each well (without a
    comparison the card's own table, ``precise_view``) and the declared targets."""
    answers = result.results.get("answers")
    word, parts = unit(words), []
    if words.fields and answers is not None and len(answers.table):
        said = "".join(f"<p>{html.escape(words(line))}</p>" for line in TEXT.how)
        parts.append(f"<h3>How it is calculated</h3>{said}")
        if precise := precise_view(result, words):
            title = f"<h3>Precise mean of each {word}</h3>"
            parts.append(f"{title}<p>{TEXT.precise_question}</p>{precise}")
    _, tabs = _targets(result, word, _field(result))
    if tabs:
        shown = tabs_html("enough", tabs, "Declared targets") if len(tabs) > 1 else tabs[0][2]
        parts.append(f"<h3>{TEXT.declared_title}</h3>{shown}")
    return "".join(parts)


def without_rare(result: Any, markup: str) -> str:
    """``markup`` (the text report's section) without the sentence on the declared rare phenotype,
    which the declared targets of ``enough_details`` hold."""
    if result.setup.rare is None:
        return markup
    head = section("targets").rare["text"].partition("{least}")[0]
    head = f"<p>{html.escape(head.format(name=result.setup.rare.phenotype))}"
    return "\n".join(line for line in markup.split("\n") if not line.startswith(head))


def _field(result: Any) -> str:
    contrast = result.results.get("contrast")
    return field_words(contrast)[0] if contrast is not None else "field"


def declared_targets(result: Any, words: Words) -> str:
    """A line for each declared target (a rare phenotype, a fingerprint), in markup."""
    lines, _ = _targets(result, unit(words), _field(result))
    return "".join(f"<p>{html.escape(line)}</p>" for line in lines)


def precise_view(result: Any, words: Words) -> str:
    """How precise the mean of each feature is in each well; empty without fields."""
    now = result.results.get("precision_now")
    if not words.fields:
        return ""
    table = precise_table(now, unit(words), "fields")
    if not table:
        return ""
    said = TEXT.precise_table.format(limit=rate(now["target"].iloc[0]), fields=BOUND_FIELDS)
    return f"<p>{html.escape(said)}</p>{table}"
