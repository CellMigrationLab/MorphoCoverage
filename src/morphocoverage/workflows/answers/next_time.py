"""“How should I plan the next experiment?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from ..._wording import count, rate
from ...sampling_unit import result_rules as rules
from ...sampling_unit.experiment_needs import (
    MEANS,
    MOST_FIELDS,
    NOW,
    RARE,
    REPEATS_VARY,
    REPRODUCIBLE,
    SMALLER,
)
from ...statistics import POWER
from .words import Words, names

TITLE = "How should I plan the next experiment?"
GENERAL = (
    "Choose the row that fits your aim. The table gives what you need and what you have, for all "
    "results together; the section above gives it for each result. Fewer fields can lower the "
    "number of reproducible differences."
)
ASSUMES = "The next experiment varies like this one."
_POWER = Fraction(POWER).limit_denominator(100)
CHANCE = f"{_POWER.numerator} in {_POWER.denominator}"
FIELDS = {
    "precise": (
        "Fields: {n} in the well that needs most, for a precise mean of {feature}. You have {have}."
    ),
    rules.DIFFERENT_DONORS: "Fields: not known for different donors.",
    rules.NO_SHARED: (
        "Fields: not known. {Image} the conditions and their control in the same repeats."
    ),
    rules.SINGLE_VALUES: "",
    rules.FEW_FIELDS: (
        f"Fields: not known. {{Image}} at least {rules.MIN_FIELDS} for each condition in each "
        "repeat."
    ),
    "not known": "Fields: not known, {reason}.",
    "enough": "Fields: you have enough ({have} {place}).",
    "keep": " {n} keep all results stable{planned}.",
    "some": (
        "Fields: about {n} {place} make {results} of {of} stable{planned}. You have {have}, for "
        "{now} of {total}."
    ),
    "many": f"Fields: more than {rules.PRACTICAL} times those you have ({{have}}).",
    "others": "Not known for: {conditions}.",
}
REPEATS = {
    "no control": "Repeats: name a control to compare with.",
    "enough": "Repeats: enough, all results are reproducible.",
    "three": f"Repeats: at least {rules.PLANNED_REPEATS} in all.",
    "donors": "Repeats: not known for different donors.",
    "not known": "Repeats: not known, {reason}.",
    "more": "Repeats: {n} in all, for about {results} of {of}.",
    "none": "Repeats: no more results are expected with {n}.",
}
PLANNED = f" when you have {rules.PLANNED_REPEATS} repeats like these"
AIMS = {
    NOW: (
        "The differences that you see now",
        f"By {rules.STABLE_SD:g} SD or {rules.SHARE_WORDS} of the difference.",
    ),
    SMALLER: ("Smaller differences", f"By {rules.FINE_SD:g} SD."),
    MEANS: ("A precise mean in every well", "Error of {limit} or less."),
    REPRODUCIBLE: (
        "More reproducible differences",
        f"Each with at least a {CHANCE} chance.",
    ),
    RARE: (
        f"Rare {{many}}, found in 1 of {1 / rules.RARE_SHARE:g} fields",
        f"Seen in {rules.RARE_FIELDS} fields, with a {rate(rules.RARE_CHANCE)} chance.",
    ),
}


def _rows(needs: pd.DataFrame, about: str) -> list[Any]:
    return list(needs[needs["about"].eq(about)].itertuples())


def fields(words: Words, needs: pd.DataFrame, table: pd.DataFrame) -> str:
    """How many fields the next experiment needs; empty where no field was recorded."""
    if not words.fields:
        return ""
    now = _rows(needs, NOW)
    if not now:  # nothing is compared
        return _precise(words, needs)
    row, judged = now[0], table[table["imaged"].ne(rules.NOT_JUDGED)]
    if judged.empty:
        reason = rules.FEW_FIELDS if row.reason == rules.ONE_FIELD else row.reason
        return words(FIELDS.get(reason, FIELDS["not known"]), reason=reason)
    have = span(judged["fields_per_well"])
    others = [c for c in table["condition"].unique() if c not in set(judged["condition"])]
    left = f" {words(FIELDS['others'], conditions=names(others))}" if others else ""
    if row.reason or row.results <= row.now < row.of:
        return words(FIELDS["many"], have=have) + left
    values = {"n": f"{row.fields_per_well:.0f}", "have": have, "planned": _planned(judged)}
    if row.now == row.of:
        keep = words(FIELDS["keep"], **values) if row.fields_per_well <= row.have_fields else ""
        return words(FIELDS["enough"], **values) + keep + left
    total = {"of": count(row.of, "result"), "total": row.of}
    return words(FIELDS["some"], results=row.results, now=row.now, **total, **values) + left


def _precise(words: Words, needs: pd.DataFrame) -> str:
    """The fields for a precise mean of the readout."""
    for row in _rows(needs, MEANS):
        if row.reason:
            return words(FIELDS["not known"], reason=row.reason)
        numbers = {"n": most(row.fields_per_well), "have": f"{row.have_fields:.0f}"}
        return words(FIELDS["precise"], feature=row.feature, **numbers)
    return ""


def most(fields: float) -> str:
    """The fields of the well that needs most for a precise mean: ``about 20``."""
    return f"about {fields:.0f}" if np.isfinite(fields) else f"more than {MOST_FIELDS}"


def span(values: pd.Series) -> str:
    """``20``, ``12 to 20``."""
    low, high = f"{values.min():.0f}", f"{values.max():.0f}"
    return low if low == high else f"{low} to {high}"


def _planned(judged: pd.DataFrame) -> str:
    """The condition that "Did I image enough?" gives too: the repeats that can be judged."""
    return PLANNED if judged["repeats_judged"].max() < rules.PLANNED_REPEATS else ""


def repeats(words: Words, needs: pd.DataFrame, table: pd.DataFrame) -> str:
    """How many repeats the next experiment needs."""
    rows = _rows(needs, REPRODUCIBLE)
    if not rows:
        return REPEATS["no control"]
    first = rows[0]
    if first.now == first.of:
        return REPEATS["enough"]
    if table["compared"].isin(rules.DECLARED_DONORS).all():
        return REPEATS["donors"]
    if table["compared"].eq(rules.UNMATCHED).all():
        return words(REPEATS["not known"], reason=rules.NOT_MATCHED)
    if table["repeats"].max() < rules.PLANNED_REPEATS:
        return REPEATS["three"]
    if first.reason:
        return words(REPEATS["not known"], reason=first.reason)
    more = [row for row in rows if np.isfinite(row.repeats) and row.results > row.now]
    if more:
        row = more[0]
        total = count(row.of, "result")
        return words(REPEATS["more"], n=f"{row.repeats:.0f}", results=row.results, of=total)
    planned = [row.repeats for row in rows if np.isfinite(row.repeats)]
    unsure = table["advice"].str.contains(rules.REPEATS_VARY, regex=False).any()
    if unsure or not planned:
        return words(REPEATS["not known"], reason=REPEATS_VARY)
    return words(REPEATS["none"], n=f"{max(planned):.0f} repeats")


def answer(words: Words, needs: pd.DataFrame, table: pd.DataFrame) -> str:
    """The answer: the fields, then the repeats."""
    said = [fields(words, needs, table), repeats(words, needs, table)]
    return " ".join(part for part in said if part)


def need(words: Words, row: Any) -> tuple[str, str]:
    """What one row of ``needs`` asks for, and what is there now."""
    held = f"{row.have_fields:.0f}" if np.isfinite(row.have_fields) else "–"
    if row.about == REPRODUCIBLE:
        have = "–"
        if np.isfinite(row.have_repeats):
            have = f"{count(int(row.have_repeats), 'repeat')}: {row.now} of {row.of}"
        if row.reason:
            return f"Not known: {row.reason}", have
        if row.now == row.of:
            return "Enough", have
        if row.results <= row.now:
            return f"No more expected with {row.repeats:.0f} repeats", have
        return f"{row.repeats:.0f} repeats: about {row.results} of {row.of}", have
    if row.reason:
        return f"Not known: {row.reason}", held
    if row.about == RARE:
        return f"{row.fields_per_condition:.0f} fields for each condition", held
    place = words("in the well that needs most" if row.about == MEANS else "{place}")
    if row.about == MEANS and not words.wells:
        place = "where most are needed"
    what = "" if row.results == row.of else f": {row.results} of {row.of}"
    needed = most(row.fields_per_well).removeprefix("about ")
    return f"{needed} fields {place}{what}", f"{held}: {row.now} of {row.of}"


def aims(words: Words, needs: pd.DataFrame) -> Iterator[tuple[str, str, list[tuple[str, str]]]]:
    """The rows of the table: the aim, what it means, what is needed and what is there."""
    for about in dict.fromkeys(needs["about"]):
        if about != REPRODUCIBLE and not words.fields:
            continue  # no field to plan
        if about == RARE and words.one == "image":
            continue  # one image is one field: a rare one has no field to be found in
        rows = [row for row in _rows(needs, about) if row.of or about == RARE]
        if rows:
            limit = "" if np.isnan(rows[0].limit) else rate(rows[0].limit)
            goal, meaning = (words(part, limit=limit) for part in AIMS[about])
            yield goal, meaning, [need(words, row) for row in rows]
