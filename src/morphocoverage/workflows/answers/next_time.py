"""“How should I plan the next experiment?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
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
from .words import Words, capital, held, names

TITLE = "How should I plan the next experiment?"
GENERAL = (
    "First correct what is listed under “To check first”. The numbers go together: image each new "
    "repeat, with its own control, in this number of wells and fields. "
    "Choose the row that fits your aim. The table gives what you need and what you have; the "
    "section above gives it for each result. Fewer fields can lower the number of reproducible "
    "differences. Choose the number of repeats before you test again: testing after each new "
    "repeat finds a few more differences that do not exist."
)
ASSUMES = "The next experiment varies like this one."
_POWER = Fraction(POWER).limit_denominator(100)
CHANCE = f"{_POWER.numerator} in {_POWER.denominator}"
FIELDS = {
    "precise": ("Fields: {n}{where}, for a precise mean of {feature}. You have {have}."),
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
    "others": "Not known for {what}: {reason}.",
    "wells": "{advice}.",
}
REPEATS = {
    "no control": "Repeats: name a control to compare with.",
    "one condition": (
        "Repeats: not known with one condition. If your {many} come from different patients or "
        "animals, adding patients or animals shows more than adding fields."
    ),
    "enough": "Repeats: enough, all results are reproducible.",
    "three": f"Repeats: at least {rules.PLANNED_REPEATS} in all, each with its control.",
    "three or more": (
        f"Repeats: at least {rules.PLANNED_REPEATS} in all, each with its control; "
        f"{rules.MANY_GUIDE} for {{of}}."
    ),
    "donors": "Repeats: not known for different donors.",
    "not known": "Repeats: how many is not known, {reason}.",
    "more": (
        "Repeats: {n} for each condition (you have {have}). {now} of {of} are reproducible now, "
        "about {results} with {n}."
    ),
    "none": (
        "Repeats: with up to {n} for each condition (you have {have}), no more results are "
        "expected to be reproducible than now ({now} of {of})."
    ),
}
PLANNED = f" when you have {rules.PLANNED_REPEATS} repeats like these"
AIMS = {
    NOW: (
        "The differences that you see now",
        f"By {rules.STABLE_SD:g} SD or {rules.SHARE_WORDS} of the difference.",
    ),
    SMALLER: ("Smaller differences", f"By {rules.FINE_SD:g} SD."),
    MEANS: (
        "A precise mean{every}",
        (
            "Of {feature}. Error of {limit} or less, also at its upper limit. In simulated data, "
            "this number of fields was enough about 4 times in 10."
        ),
    ),
    REPRODUCIBLE: (
        "More reproducible differences",
        f"Each with about a {CHANCE} chance.",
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
    have, left = span(judged["fields_per_well"]), _not_judged(words, table)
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
        have = held(row.have_fields, row.fields_per_well)
        numbers = {"n": most(row.fields_per_well), "have": have, "where": where(words, row)}
        return words(FIELDS["precise"], feature=row.feature, **numbers)
    return ""


def _not_judged(words: Words, table: pd.DataFrame) -> str:
    """The conditions, else the number of results, whose fields cannot be judged, and why."""
    without = table["imaged"].eq(rules.NOT_JUDGED)
    if not without.any():
        return ""
    known = set(table.loc[~without, "condition"])
    others = [c for c in table["condition"].unique() if c not in known]
    rows = table[without & table["condition"].isin(others)] if others else table[without]
    what = names(others) if others else count(len(rows), "result")
    return " " + words(FIELDS["others"], what=what, reason=rows["imaged_reason"].mode().iloc[0])


def unit(words: Words) -> str:
    """What the fields for a precise mean are counted in."""
    return "well" if words.wells else "sample"


def where(words: Words, row: Any) -> str:
    """Which of the ``row.of`` wells a number of fields is for; empty with only one."""
    return f" in the {unit(words)} that needs most" if row.of > 1 else ""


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


def at_least(rows: pd.DataFrame, word: str) -> str:
    """The repeats needed where the results ``rows`` have fewer than 3: the same everywhere."""
    many = int(rows["repeats_guide"].eq(rules.MANY_GUIDE).sum())
    kind = "three or more" if many else "three"
    return REPEATS[kind].format(of=count(many, word))


def _more(rows: Iterable[Any]) -> Any:
    """The first number of repeats planned for that makes more results reproducible, else None."""
    return next((r for r in rows if np.isfinite(r.repeats) and r.results > r.now), None)


def planned(needs: pd.DataFrame, table: pd.DataFrame) -> float:
    """The repeats in all that the next experiment is said for; NaN when no number is."""
    few = table["repeats"].max() < rules.PLANNED_REPEATS if len(table) else True
    row = None if few else _more(_rows(needs, REPRODUCIBLE))
    return np.nan if row is None else float(row.repeats)


def repeats(words: Words, needs: pd.DataFrame, table: pd.DataFrame, conditions: int = 2) -> str:
    """How many repeats the next experiment needs, for data of so many ``conditions``."""
    rows = _rows(needs, REPRODUCIBLE)
    if not rows:
        return words(REPEATS["one condition" if conditions == 1 else "no control"])
    first = rows[0]
    if first.now == first.of:
        return REPEATS["enough"]
    donors = table["compared"].isin(rules.DECLARED_DONORS)
    apart = table["compared"].eq(rules.NO_GEL)
    if donors.any() and (donors | apart).all():
        return REPEATS["donors"]
    if table["compared"].eq(rules.UNMATCHED).all():
        return words(REPEATS["not known"], reason=rules.NOT_MATCHED)
    if apart.all():
        return words(REPEATS["not known"], reason=rules.OTHER_GELS)
    if table["repeats"].max() < rules.PLANNED_REPEATS:
        return at_least(table, "result")
    if first.reason:
        return words(REPEATS["not known"], reason=first.reason)
    values = {"have": span(table["repeats"]), "of": count(first.of, "result"), "now": first.now}
    if more := _more(rows):
        numbers = {"n": f"{more.repeats:.0f}", "results": more.results}
        return words(REPEATS["more"], **numbers, **values)
    planned = [row.repeats for row in rows if np.isfinite(row.repeats)]
    unsure = table["advice"].str.contains(rules.REPEATS_VARY, regex=False).any()
    if unsure or not planned:
        return words(REPEATS["not known"], reason=REPEATS_VARY)
    return words(REPEATS["none"], n=f"{max(planned):.0f}", **values)


def answer(
    words: Words,
    needs: pd.DataFrame,
    table: pd.DataFrame,
    conditions: int = 2,
    *,
    brief: bool = False,
) -> str:
    """The answer: the wells where only one was recorded, the fields, then the repeats; ``brief``:
    the first sentence of each."""
    said = []
    if len(table) and table["advice"].str.contains(rules.TWO_WELLS, regex=False).any():
        said.append(words(FIELDS["wells"], advice=capital(rules.TWO_WELLS)))
    said += [fields(words, needs, table), repeats(words, needs, table, conditions)]
    if brief:
        said = [f"{part.split('. ')[0].removesuffix('.')}." for part in said if part]
    return " ".join(part for part in said if part)


def need(words: Words, row: Any) -> tuple[str, str]:
    """What one row of ``needs`` asks for, and what is there now."""
    held = f"{row.have_fields:.0f}" if np.isfinite(row.have_fields) else "–"
    if row.about == REPRODUCIBLE:
        have = "–"
        if np.isfinite(row.have_repeats):
            tested = row.have_repeats >= rules.PLANNED_REPEATS
            now = f"{row.now} of {row.of}" if tested else "not tested yet"
            have = f"{count(int(row.have_repeats), 'repeat')}: {now}"
        if row.reason:
            return f"Not known: {row.reason}", have
        if row.now == row.of:
            return "Enough", have
        if row.results <= row.now:
            return f"With {row.repeats:.0f} repeats, no more than now is expected", have
        return f"{row.repeats:.0f} repeats: about {row.results} of {row.of}", have
    if row.reason:
        return f"Not known: {row.reason}", held
    if row.about == RARE:
        return f"{row.fields_per_condition:.0f} fields for each condition", held
    mean = row.about == MEANS
    place = where(words, row) if mean else words(" {place}")
    of = count(row.of, unit(words) if mean else "result")
    what = "" if row.results == row.of else f", for {row.results} of {of}"
    needed = most(row.fields_per_well).removeprefix("about ")
    return f"{needed} fields{place}{what}", f"{held}: {row.now} of {row.of}"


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
            every = f" in every {unit(words)}" if rows[0].of > 1 else ""
            values = {"limit": limit, "feature": rows[0].feature, "every": every}
            goal, meaning = (words(part, **values) for part in AIMS[about])
            yield goal, meaning, [need(words, row) for row in rows]
