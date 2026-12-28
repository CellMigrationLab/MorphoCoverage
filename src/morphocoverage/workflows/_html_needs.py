"""What the next experiment needs for each goal (private; ``html_report``): the table "If you
care about ..." and its line at the top of the page.

Every number is a row of ``ResultAnswers.needs``; nothing is calculated here.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .._wording import count, listing
from ..sampling_unit import result_rules as rules
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ._answers_text import capital

# The goals of ``ResultAnswers.needs``.
NOW, SMALLER, MEANS = "differences seen now", "smaller differences", "mean of each well"
MORE_REPRODUCIBLE, RARE = "reproducible differences", "rare cells"


def _t(text: Any) -> str:
    return html.escape(str(text))


# The rows of "If you care about ...": the goal and what it means.
_GOALS = {
    NOW: (
        "The differences that you see now",
        (
            "Other fields move each result by 0.2 SD or less, or by a fifth of the difference or "
            "less (as in “Did I image enough?”)."
        ),
    ),
    SMALLER: (
        "Smaller differences",
        f"Other fields move every result by {rules.FINE_SD:g} SD or less.",
    ),
    MEANS: (
        "A precise mean in every well",
        "Error of at most 5%, counting fields. You do not need this to see a difference.",
    ),
    MORE_REPRODUCIBLE: (
        "More reproducible differences",
        "Each has at least a 4 in 5 chance.",
    ),
    RARE: (
        "Rare cells, found in 1 of 10 fields",
        "At least 2 fields show them, with a 95% chance.",
    ),
}
FEWER = "Fewer fields can lower the number of reproducible differences. This is not calculated."

NO_REPEATS_NUMBER = "The number of repeats cannot be calculated from one value for each repeat."


def _repeats_need(row: Any) -> tuple[str, str]:
    """What more repeats would bring, and what is there now."""
    now = _t(f"{count(int(row.have_repeats), 'repeat')}: {row.now} of {row.of} are reproducible.")
    if row.now == row.of:
        return "Nothing to gain: all are reproducible.", now
    if not np.isfinite(row.repeats):
        return "–", now
    if row.have_repeats >= MIN_REPEATS and row.results <= row.now:
        return f"No more are expected with {row.repeats:.0f} repeats", now
    about = f" for about {row.results}" if row.results else ""
    return f"<strong>{row.repeats:.0f} repeats</strong>{about}", now


def _need(row: Any) -> tuple[str, str]:
    """What one row of ``needs`` asks for, and what is there now."""
    have = row.have_fields
    if row.reason:
        return _t(f"Not calculated: {row.reason}"), "–"
    if row.about == MORE_REPRODUCIBLE:
        return _repeats_need(row)
    each = row.fields_per_condition if row.about == RARE else row.fields_per_well
    place = {RARE: "for each condition", MEANS: "in the well that needs most"}
    where = place.get(row.about, "in each well")
    held = f"{have:.0f}" if np.isfinite(have) else ""
    if not np.isfinite(each):
        need = "more than 4 times the fields that you have"
        return need, _t(
            f"{held}. {f'Enough for {row.now} of {row.of}.' if row.now else 'Not enough yet.'}"
        )
    what = f"{'wells' if row.about == MEANS else 'results'}"
    part = f" Enough for {row.now} of {row.of} {what}." if row.now else " Not enough yet."
    enough = "Enough." if np.isfinite(have) and have >= each else part.strip()
    return f"<strong>{each:.0f} fields</strong> {where}", _t(f"{held}. {enough}".strip())


def _numbers(needs: pd.DataFrame) -> Any:
    """What the goals need, in fields or repeats: all missing when nothing is calculated."""
    held = needs[needs["reason"].eq("")]
    return held[["fields_per_well", "fields_per_condition", "repeats"]].to_numpy(float).ravel()


def next_table(needs: pd.DataFrame, settings: dict[str, Any], words: Callable[[str], str]) -> str:
    """The table "If you care about ...", one row for each goal; ``words`` writes the goals in
    the page's words for its observations. Empty when no goal has a number."""
    body, missing = [], []
    if settings.get("sampled") == "single values":  # no fields to plan
        needs = needs[needs["about"].eq(MORE_REPRODUCIBLE)]
    # Nothing to say it of; one image is one field, so a rare image has no field to be found in.
    rare = words("cells") != "images"
    needs = needs[needs["of"].gt(0) | (needs["about"].eq(RARE) & rare)]
    for about, rows in needs.groupby("about", sort=False):
        goal, meaning = _GOALS[about]
        if rows["reason"].ne("").all():  # said once under the table, never a row without a number
            missing += [(goal, str(reason)) for reason in rows["reason"].unique()[:1]]
            continue
        named = [str(f) for f in rows["feature"].unique() if f]
        meaning = f"{listing(named, 2)}. {meaning}" if about == MEANS and named else meaning
        cells = [_need(row) for row in rows.itertuples()]
        need = "<br>".join(dict.fromkeys(c[0] for c in cells))
        have = "<br>".join(dict.fromkeys(c[1] for c in cells))
        body.append(
            f'<tr><td><strong>{_t(words(goal))}</strong><span class="note">{_t(words(meaning))}'
            f"</span></td><td>{need}</td><td>{have}</td></tr>"
        )
    if not any(np.isfinite(value) for value in _numbers(needs)):
        return ""
    if missing and set(needs.loc[needs["reason"].eq(""), "about"]) == {RARE}:
        return _too_small(needs)
    left = "".join(f"<li>{_t(words(goal))}: {_t(words(reason))}.</li>" for goal, reason in missing)
    left = f'<p class="note">Not calculated:</p><ul class="note">{left}</ul>' if left else ""
    return (
        '<div class="table-wrap"><table class="care"><thead><tr><th>If you care about …</th>'
        f"<th>you need</th><th>you have</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
        f"</div>{left}"
    )


def _too_small(needs: pd.DataFrame) -> str:
    """In place of a table with nothing but rare cells: what to image so that it can be
    calculated."""
    few = needs["reason"].str.contains("fewer than").any()
    first = (
        f"Image at least {rules.MIN_FIELDS} fields for each condition in each repeat"
        if few
        else "Image the control and the conditions in the same repeats"
    )
    return (
        f"<p><strong>These data are too few to plan from.</strong> {first}, then run this report "
        "again. It then says how many fields and repeats you need.</p>"
    )


def precise_line(needs: pd.DataFrame, words: Callable[[str], str]) -> str:
    """Without a comparison: how many wells have a precise mean now, and what the others need."""
    row = next(needs[needs["about"].eq(MEANS)].itertuples(), None)
    if row is None or not row.of:
        return ""
    wells = count(int(row.of), "well")
    said = f"<strong>{_t(row.feature)}: a precise mean in {row.now} of {wells}.</strong>"
    if row.reason:
        return words(f"{said} {_t(capital(row.reason))}.")
    if row.fields_per_well > row.have_fields:
        said += (
            f" The well that needs most needs about {row.fields_per_well:.0f} fields (you have "
            f"{row.have_fields:.0f})."
        )
    return words(said)


def next_line(needs: pd.DataFrame, caution: bool = True) -> str:
    """The next experiment in a line, for "In short" (with ``caution``: what fewer fields can
    cost, which the card says apart) and the top of its card; empty when nothing is
    calculated."""
    said = []
    held = needs.loc[needs["about"].eq(MORE_REPRODUCIBLE), "have_repeats"]
    ahead = f"with {MIN_REPEATS} repeats, " if held.lt(MIN_REPEATS).any() else ""
    for row in needs[needs["about"].eq(NOW)].itertuples():
        if row.reason or not np.isfinite(row.have_fields):
            continue
        if np.isfinite(row.fields_per_well) and row.fields_per_well <= row.have_fields:
            said.append(
                f"{ahead}{row.fields_per_well:.0f} fields in each well keep the differences seen "
                f"now stable (you have {row.have_fields:.0f})."
            )
            if caution:
                said.append("but fewer fields can lower the number of reproducible differences.")
        elif np.isfinite(row.fields_per_well):
            said.append(
                f"{ahead}about {row.fields_per_well:.0f} fields in each well would make the "
                f"differences seen now stable (you have {row.have_fields:.0f})."
            )
    for row in needs[needs["about"].eq(MORE_REPRODUCIBLE)].itertuples():
        if row.have_repeats < MIN_REPEATS:
            said.append(
                f"at least {MIN_REPEATS} repeats are needed to call a difference reproducible."
            )
            break
    return capital(" ".join(capital(s) for s in said))


__all__ = ["FEWER", "NO_REPEATS_NUMBER", "next_line", "next_table", "precise_line"]
