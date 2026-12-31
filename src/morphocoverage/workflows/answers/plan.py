"""“Is the difference seen, and what should I add?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..._wording import count
from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from ...sampling_unit.repeat_plan import MAX_REPEATS
from .compared import why_not_result
from .conditions import FEW
from .next_time import at_least, donors, span
from .words import Words, about, capital, held, names

TEXT = section("plan")


def texts(table: pd.DataFrame) -> dict[str, str]:
    """How to read the section and what it assumes, where the donors need other texts."""
    return {"about": TEXT.general_donors, "assumes": TEXT.assumes_donors} if donors(table) else {}


def result(words: Words, row: Any) -> str:
    """What the repeats show of one result."""
    judged = count(int(row.repeats_judged), "repeat")
    if row.compared == rules.FEW_DONORS:
        return why_not_result(words, row).removesuffix(".")
    kind = rules.ONE_VALUE if row.advice == rules.ONE_VALUE else row.result
    if f"{kind}, donors" in TEXT.answers and row.compared in rules.DECLARED_DONORS:
        kind = f"{kind}, donors"
    elif kind == rules.REPRODUCIBLE and row.repeats and not row.same_direction:
        kind = "most"
    elif kind == rules.REPRODUCIBLE and row.repeats_judged and not row.seen:
        kind = "together"
    held = count(int(row.repeats), "repeat")
    return words(TEXT.answers[kind], seen=row.seen, judged=judged, way=row.same_way, repeats=held)


def _fields(words: Words, row: Any, known: str, many: str) -> str:
    """The fields that one result needs, in the words ``known``, or ``many`` without a number."""
    text = TEXT.add[known if np.isfinite(row.fields_needed) else many]
    return words(text, n=f"{row.fields_needed:.0f}", have=held(row.fields_per_well))


# The advices whose words have no number; the reason of the wells is in the condition's line.
_PLAIN = {rules.FIVE_FIELDS: "five fields", rules.TWO_WELLS: "two wells"}


def add(words: Words, row: Any) -> list[str]:
    """What to add for one result, a line each."""
    said = []
    for what in _advices(words, row):
        kind, values = _PLAIN.get(what, ""), {}
        if what == rules.MORE_FIELDS:
            said.append(_fields(words, row, "fields", "many fields"))
            continue
        if what == rules.MORE_REPEATS and row.repeats_guide:
            kind, values = "guide", {"guide": row.repeats_guide}
        elif what == rules.MORE_REPEATS:
            kind = "repeats" if np.isfinite(row.more_repeats) else "more repeats"
            values = {"n": f"{row.repeats + row.more_repeats:.0f}", "have": row.repeats}
        elif what == rules.TOO_MANY:
            kind, values = "many repeats", {"n": _many(pd.Series([row.repeats_needed]))}
        elif what == rules.MORE_WELLS:
            kind, values = "wells", {"have": row.wells, "reason": _why_wells([row])}
        other = capital(TEXT.in_words.get(what, what))
        said.append(words(TEXT.add[kind], **values) if kind else other)
        if what == rules.NOTHING and row.imaged == rules.SIZE_UNCERTAIN:
            said.append(_fields(words, row, "size", "many, size"))
    return [*said, TEXT.follow.get(row.follow, capital(row.follow))] if row.follow else said


def _advices(words: Words, row: Any) -> list[str]:
    """The advices of one result; a number of fields says more than the least that is needed, and
    where each field is a whole well the advice on wells says both."""
    given = row.advice.split("; ")
    more = rules.MORE_FIELDS in given and np.isfinite(row.fields_needed)
    more = more or (words.whole_wells and rules.TWO_WELLS in given)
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
    if {rules.SIZE_CHANGES, rules.DIRECTION_CHANGES} <= set(reasons):
        both = TEXT.in_words["size, direction"]
        return ", or ".join([rules.WELLS_DIFFER] * (rules.WELLS_DIFFER in reasons) + [both])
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
    ``most``: only the so many advices, the first of the rules and those that concern most
    results, with the repeats ``planned``; how many are left out is said."""
    given = pd.Series([_advices(words, row) for row in rows.itertuples()], rows.index)
    held = {w: rows[given.map(lambda all_, w=w: w in all_).astype(bool)] for w in rules.ADVICE}
    held = {what: own for what, own in held.items() if what != rules.NOTHING and len(own)}
    first = sorted(held, key=lambda what: (what != next(iter(held)), -len(held[what])))[:most]
    first += [rules.MORE_REPEATS] if np.isfinite(planned) else []
    said = [
        _advice(words, what, own, rows, word, planned, brief)
        for what, own in held.items()
        if what in first
    ]
    if left := len(held) - len(said):
        said.append(TEXT.lines["cut"].format(n=left))
    follow = rows[rows["follow_first"].astype(bool)]
    if len(follow) and word == "feature" and most is None:
        said.append(words(TEXT.lines["follow"], names=names(follow["feature"])))
    if given.map(lambda all_: all_[0] == rules.NOTHING).all():
        said.insert(0, TEXT.lines["shown"])
        if len(own := rows[rows["imaged"].eq(rules.SIZE_UNCERTAIN)]):
            more = _advice(words, rules.MORE_FIELDS, own, rows, word, planned, brief)
            said.insert(1, TEXT.lines["size"].format(more=f"{more[:1].lower()}{more[1:]}"))
    return said


def once(said: Sequence[list[str]], keep: str = "") -> tuple[list[str], list[list[str]]]:
    """The lines that each of ``said`` holds, to be said once (never ``keep``), and what is left of
    each."""
    every = [x for x in said[0] if x != keep and all(x in own for own in said)]
    every = every if len(said) > 1 else []
    return every, [[x for x in own if x not in every] for own in said]


def by_condition(said: Sequence[list[str]]) -> tuple[str, list[list[str]]]:
    """What to add for every condition, in a sentence, and what is left of the lines of each
    (``said``); with ``FEW`` conditions, each keeps its own."""
    every, own = once(said, TEXT.lines["shown"]) if len(said) > FEW else ([], list(said))
    advice = " ".join(every).removesuffix(".")
    return TEXT.every_condition.format(advice=advice) if every else "", own


def _many(needed: pd.Series) -> str:
    """The repeats of a plan that asks for very many: ``about 22``, ``about 22, or
    more than 30``."""
    known, beyond = needed[np.isfinite(needed)], f"more than {MAX_REPEATS}"
    if known.empty:
        return beyond
    return f"about {span(known)}" + ("" if len(known) == len(needed) else f", or {beyond}")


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
