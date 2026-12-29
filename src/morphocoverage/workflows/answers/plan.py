"""“Is the difference seen, and what should I add?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..._wording import count
from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from ...sampling_unit.repeat_plan import MAX_REPEATS
from .compared import why_not_result
from .next_time import at_least, span
from .words import Words, about, capital, held, names

TEXT = section("plan")


def result(words: Words, row: Any) -> str:
    """What the repeats show of one result."""
    judged = count(int(row.repeats_judged), "repeat")
    if row.compared == rules.FEW_DONORS:
        return why_not_result(words, row).removesuffix(".")
    kind = rules.ONE_VALUE if row.advice == rules.ONE_VALUE else row.result
    if kind == rules.REPRODUCIBLE and row.repeats and not row.same_direction:
        kind = "most"
    elif kind == rules.REPRODUCIBLE and row.repeats_judged and not row.seen:
        kind = "together"
    held = count(int(row.repeats), "repeat")
    return words(TEXT.answers[kind], seen=row.seen, judged=judged, way=row.same_way, repeats=held)


def add(words: Words, row: Any) -> list[str]:
    """What to add for one result, a line each."""
    said = []
    for what in _advices(row):
        kind, values = "", {}
        if what == rules.FIVE_FIELDS:
            kind = "five fields"
        elif what == rules.MORE_FIELDS:
            kind = "fields" if np.isfinite(row.fields_needed) else "many fields"
            have = held(row.fields_per_well, row.fields_needed)
            values = {"n": f"{row.fields_needed:.0f}", "have": have}
        elif what == rules.MORE_REPEATS and row.repeats_guide:
            kind, values = "guide", {"guide": row.repeats_guide}
        elif what == rules.MORE_REPEATS:
            kind = "repeats" if np.isfinite(row.more_repeats) else "more repeats"
            values = {"n": f"{row.repeats + row.more_repeats:.0f}", "have": row.repeats}
        elif what == rules.TOO_MANY:
            kind, values = "many repeats", {"n": _many(pd.Series([row.repeats_needed]))}
        elif what == rules.MORE_WELLS:
            kind, values = "wells", {"have": row.wells, "reason": _why_wells([row])}
        other = capital(about(TEXT.in_words.get(what, what), row.condition))
        said.append(words(TEXT.add[kind], **values) if kind else other)
    return [*said, capital(row.follow)] if row.follow else said


def _advices(row: Any) -> list[str]:
    """The advices of one result; a number of fields says more than the least that is needed."""
    given = row.advice.split("; ")
    more = rules.MORE_FIELDS in given and np.isfinite(row.fields_needed)
    return [what for what in given if not (more and what == rules.FIVE_FIELDS)]


def _why_wells(rows: Iterable[Any]) -> str:
    """Why more wells are advised for the results ``rows``."""
    reasons = [
        rules.WELLS_DIFFER
        if row.same_direction
        else rules.SIZE_CHANGES
        if row.result == rules.SIZE_DIFFERS
        else rules.DIRECTION_CHANGES
        for row in rows
    ]
    return " or ".join(dict.fromkeys(reasons))


def lines(
    words: Words,
    rows: pd.DataFrame,
    word: str = "feature",
    planned: float = np.nan,
    brief: bool = False,
    most: int | None = None,
) -> list[str]:
    """What to add for the results ``rows`` of one condition: each advice once, in the order of
    the rules, and for how many of them; ``brief``: without the reasons. ``planned``: the repeats
    that the next experiment is said for (``next_time.planned``); NaN when it gives no number.
    ``most``: only the so many advices that concern most results, and the repeats ``planned``."""
    given = pd.Series([_advices(row) for row in rows.itertuples()], rows.index)
    held = {w: rows[given.map(lambda all_, w=w: w in all_).astype(bool)] for w in rules.ADVICE}
    held = {what: own for what, own in held.items() if what != rules.NOTHING and len(own)}
    first = sorted(held, key=lambda what: -len(held[what]))[:most]
    first += [rules.MORE_REPEATS] if np.isfinite(planned) else []
    said = [
        _advice(words, what, own, rows, word, planned, brief)
        for what, own in held.items()
        if what in first
    ]
    follow = rows[rows["follow_first"].astype(bool)]
    if len(follow) and word == "feature" and most is None:
        said.append(words(TEXT.lines["follow"], names=names(follow["feature"])))
    if given.map(lambda all_: all_[0] == rules.NOTHING).all():
        said.insert(0, TEXT.lines["shown"])
    return said


def _many(needed: pd.Series) -> str:
    """The repeats of a plan that asks for very many: ``about 22``, ``22 or more``."""
    if np.isfinite(needed).all():
        return f"about {span(needed)}"
    least = needed.min()
    return f"{least:.0f} or more" if np.isfinite(least) else f"more than {MAX_REPEATS}"


def _planned_numbers(what: str, own: pd.DataFrame, planned: float) -> tuple[str, dict[str, Any]]:
    """The line and the numbers for more repeats, or more fields, for the results ``own``."""
    repeats = what == rules.MORE_REPEATS
    needed = own["repeats"] + own["more_repeats"] if repeats else own["fields_needed"]
    known = needed[np.isfinite(needed)]
    values = {"numbers": span(known) if len(known) else "", "left": len(needed) - len(known)}
    reached = int((own["repeats_needed"] <= planned).sum()) if repeats else 0
    if len(known) == len(needed) and 0 < reached < len(own):
        return "planned", values | {"n": f"{planned:.0f}", "reached": reached}
    none = "more " if repeats else "many "
    kind = "" if len(known) == len(needed) else "some " if len(known) else none
    return kind + what.split()[1], values


def _advice(
    words: Words,
    what: str,
    own: pd.DataFrame,
    rows: pd.DataFrame,
    word: str,
    planned: float,
    brief: bool,
) -> str:
    """The advice ``what`` for the results ``own``, of the condition's ``rows``."""
    advice = capital(about(TEXT.in_words.get(what, what), own["condition"].iloc[0]))
    many = count(len(own), word)
    of, end = ("", f": {many}") if brief else (f" for {many}", "")
    values: dict[str, Any] = {"advice": advice, "of": of, "end": end, "rest": ""}
    kind = "every" if len(own) == len(rows) or what == rules.TWO_WELLS else "some"
    if what == rules.MORE_REPEATS and rows["repeats"].max() < rules.PLANNED_REPEATS:
        return at_least(rows, word)
    if what in (rules.MORE_REPEATS, rules.MORE_FIELDS):
        kind, numbers = _planned_numbers(what, own, planned)
        values |= numbers
    if what == rules.MORE_WELLS:
        kind = "wells"
        values["reason"] = "" if brief else f": {_why_wells(own.itertuples())}"
    if what == rules.TOO_MANY:
        kind, values["numbers"] = f"very many, {kind}", _many(own["repeats_needed"])
    if what == rules.ONE_VALUE:
        kind, values["named"] = "one value", many
    if brief:
        values["advice"] = TEXT.brief.get(what) or advice.split(". ")[0].split(": ")[0]
    elif ". " in advice:  # the count stands before the note
        values["advice"], rest = advice.split(". ", 1)
        values["rest"] = f" {rest}."
    return words(TEXT.lines[kind], **values)
