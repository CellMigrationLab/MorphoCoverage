"""“How should I plan the next experiment?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from ..._wording import count, rate
from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from ...sampling_unit.experiment_needs import (
    MEANS,
    MOST_FIELDS,
    NOW,
    RARE,
    REPEATS_VARY,
    REPRODUCIBLE,
)
from ...statistics import POWER
from .words import Words, capital, held, names

TEXT = section("next_time")

_POWER = Fraction(POWER).limit_denominator(100)
MANY = rules.MANY_GUIDE
CHANCE = f"{_POWER.numerator} in {_POWER.denominator}"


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
        return words(TEXT.fields.get(reason, TEXT.fields["not known"]), reason=reason)
    have, left = span(judged["fields_per_well"]), _not_judged(words, table)
    if row.reason or row.results <= row.now < row.of:
        return words(TEXT.fields["many"], have=have) + left
    planned = words(_planned(judged), these=these(*judged[["repeats", "repeats_judged"]].max()))
    values = {"n": f"{row.fields_per_well:.0f}", "have": have, "planned": planned}
    if row.now == row.of:
        keep = (
            words(TEXT.fields["keep"], **values) if row.fields_per_well <= row.have_fields else ""
        )
        return words(TEXT.fields["enough"], **values) + keep + left
    total = {"of": count(row.of, "result"), "total": row.of}
    rest = words(TEXT.fields["some, rest"], left=row.of - row.results)
    total["rest"] = rest if row.results < row.of else ""
    return words(TEXT.fields["some"], results=row.results, now=row.now, **total, **values) + left


def these(repeats: int, judged: int) -> str:
    """How the repeats that can be ``judged``, of all the ``repeats``, are called."""
    return TEXT.these["some" if repeats > judged else "one" if judged == 1 else "several"]


def _precise(words: Words, needs: pd.DataFrame) -> str:
    """The fields for a precise mean of the readout."""
    for row in _rows(needs, MEANS):
        if row.reason:
            return words(TEXT.fields["not known"], reason=row.reason)
        have = held(row.have_fields, row.fields_per_well)
        numbers = {"n": most(row.fields_per_well), "have": have, "where": where(words, row)}
        return words(TEXT.fields["precise"], feature=row.feature, **numbers)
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
    return " " + words(
        TEXT.fields["others"], what=what, reason=rows["imaged_reason"].mode().iloc[0]
    )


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
    return TEXT.planned if judged["repeats_judged"].max() < rules.PLANNED_REPEATS else ""


def at_least(rows: pd.DataFrame, word: str) -> str:
    """The repeats needed where the results ``rows`` have fewer than 3: the same everywhere."""
    many = int(rows["repeats_guide"].eq(MANY).sum())
    kind = "three or more" if many else "three"
    return TEXT.repeats[kind].format(of=count(many, word))


def _under_three(table: pd.DataFrame | None) -> str:
    """The repeats needed for the results of ``table`` with fewer than 3; empty without one."""
    rows = None if table is None else table[table["repeats"] < rules.PLANNED_REPEATS]
    return "" if rows is None or rows.empty else at_least(rows, "result")


def _more(rows: Iterable[Any]) -> Any:
    """The first number of repeats planned for that makes more results reproducible, else None."""
    return next((r for r in rows if np.isfinite(r.repeats) and r.results > r.now), None)


def planned(needs: pd.DataFrame, table: pd.DataFrame) -> float:
    """The repeats in all that the next experiment is said for; NaN when no number is."""
    few = table["repeats"].max() < rules.PLANNED_REPEATS if len(table) else True
    row = None if few else _more(_rows(needs, REPRODUCIBLE))
    return np.nan if row is None else float(row.repeats)


def _more_than_a_few(table: pd.DataFrame) -> str:
    """The results with fewer than 3 repeats that need more than the number said, if any."""
    few = table["repeats"].lt(rules.PLANNED_REPEATS) & table["repeats_guide"].eq(MANY)
    return TEXT.repeats["more, few"].format(of=count(int(few.sum()), "result")) if few.any() else ""


def repeats(words: Words, needs: pd.DataFrame, table: pd.DataFrame, conditions: int = 2) -> str:
    """How many repeats the next experiment needs, for data of so many ``conditions``."""
    rows = _rows(needs, REPRODUCIBLE)
    if not rows:
        return words(TEXT.repeats["one condition" if conditions == 1 else "no control"])
    first = rows[0]
    if first.now == first.of:
        return TEXT.repeats["enough"]
    donors = table["compared"].isin(rules.DECLARED_DONORS)
    apart = table["compared"].eq(rules.NO_GEL)
    if donors.any() and (donors | apart).all():
        return TEXT.repeats["donors"]
    if table["compared"].eq(rules.UNMATCHED).all():
        return words(TEXT.repeats["not known"], reason=rules.NOT_MATCHED)
    if apart.all():
        return words(TEXT.repeats["not known"], reason=rules.OTHER_GELS)
    if table["repeats"].max() < rules.PLANNED_REPEATS:
        return at_least(table, "result")
    if first.reason:
        return words(TEXT.repeats["not known"], reason=first.reason)
    values = {"have": span(table["repeats"]), "of": count(first.of, "result"), "now": first.now}
    if more := _more(rows):
        numbers = {"n": f"{more.repeats:.0f}", "results": more.results}
        numbers["few"] = _more_than_a_few(table) if more.repeats <= rules.FEW_PLANNED else ""
        return words(TEXT.repeats["more"], **numbers, **values)
    if few := _under_three(table):
        return few
    planned = [row.repeats for row in rows if np.isfinite(row.repeats)]
    unsure = table["advice"].str.contains(rules.REPEATS_VARY, regex=False).any()
    if unsure or not planned:
        return words(TEXT.repeats["not known"], reason=REPEATS_VARY)
    return words(TEXT.repeats["none"], n=f"{max(planned):.0f}", **values)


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
        said.append(words(TEXT.fields["wells"], advice=capital(rules.TWO_WELLS)))
    if wells := int(table["advice"].str.contains(rules.MORE_WELLS).sum()) if len(table) else 0:
        said.append(words(TEXT.fields["more wells"], of=count(wells, "result")))
    said += [fields(words, needs, table), repeats(words, needs, table, conditions)]
    if brief:
        said = [f"{part.split('. ')[0].removesuffix('.')}." for part in said if part]
    return " ".join(part for part in said if part)


def need(words: Words, row: Any, few: str = "") -> tuple[str, str]:
    """What one row of ``needs`` asks for, and what is there now; ``few``: what the results with
    fewer than 3 repeats need, where no more reproducible ones are expected."""
    held = count(round(row.have_fields), "field") if np.isfinite(row.have_fields) else "–"
    if row.about == REPRODUCIBLE:
        have = "–"
        if np.isfinite(row.have_repeats):
            tested = row.have_repeats >= rules.PLANNED_REPEATS
            numbers = {"have": count(int(row.have_repeats), "repeat"), "now": row.now, "of": row.of}
            have = TEXT.need["have, repeats" if tested else "have, not tested"].format(**numbers)
        if row.reason:
            return f"Not known: {row.reason}", have
        if row.now == row.of:
            return "Enough", have
        if row.results <= row.now:
            return few or words(TEXT.repeats["even"], n=f"{row.repeats:.0f}"), have
        return f"{row.repeats:.0f} repeats: about {row.results} of {row.of}", have
    if row.reason:
        return f"Not known: {row.reason}", held
    if row.about == RARE:
        return TEXT.need["rare"].format(n=f"{row.fields_per_condition:.0f}"), held
    mean = row.about == MEANS
    place = where(words, row) if mean else words(" {place}")
    of = count(row.of, unit(words) if mean else "result")
    what = "" if row.results == row.of else f", for {row.results} of {of}"
    needed = most(row.fields_per_well).removeprefix("about ")
    have = TEXT.need["have, fields"].format(have=held, now=row.now, of=row.of)
    return f"{needed} fields{place}{what}", have


def aims(
    words: Words, needs: pd.DataFrame, table: pd.DataFrame | None = None
) -> Iterator[tuple[str, str, list[tuple[str, str]]]]:
    """The rows of the table: the aim, what it means, what is needed and what is there
    (``table``: the results)."""
    few = _under_three(table).partition(": ")[2]
    for about in dict.fromkeys(needs["about"]):
        if about != REPRODUCIBLE and not words.fields:
            continue  # no field to plan
        if about == RARE and words.one in ("image", "field"):
            continue  # it is one field: a rare one has no field to be found in
        rows = [row for row in _rows(needs, about) if row.of or about == RARE]
        if rows:
            limit = "" if np.isnan(rows[0].limit) else rate(rows[0].limit)
            every = f" in every {unit(words)}" if rows[0].of > 1 else ""
            note = "" if rows[0].reason else f" {TEXT.need['number']}"
            values = {"limit": limit, "feature": rows[0].feature, "every": every}
            values["number_note"] = note
            goal, meaning = (words(part, **values) for part in TEXT.aims[about])
            told = [need(words, row, few and capital(few)) for row in rows]
            # No more is expected with the most repeats: the fewer ones say nothing else.
            if about == REPRODUCIBLE and not _more(rows):
                told = told[-1:]
            yield goal, meaning, told
