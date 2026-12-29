"""“Is the difference seen, and what should I add?” (private; ``answers``)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..._wording import count
from ...sampling_unit import result_rules as rules
from ...sampling_unit.repeat_plan import MAX_REPEATS
from .compared import why_not_result
from .next_time import at_least, span
from .words import Words, about, capital, held, names

TITLE = "Is the difference from the control seen, and what should I add?"
GENERAL = (
    "The result, then what you can add. Before you add repeats, compare the repeats {compare}: if "
    "one differs from the others, find out why first. The numbers are a guide: they assume that "
    "the next repeats are like these. Each new repeat needs its own control."
)
# Above the table, when it shows a symbol for each repeat.
EACH_REPEAT = (
    "One symbol for each repeat. “Seen” counts fields: one repeat shows the difference, also when "
    "other fields are drawn. A candidate counts {many}, so it can be “Not seen”. A result can be "
    "seen in every repeat and not be reproducible, when its size varies. It can also be "
    "reproducible when a repeat goes in the other direction: the test across the repeats decides."
)
ASSUMES = (
    "The repeats are independent experiments. “Not seen” and “Not reproducible” "
    "do not show that there is no effect."
)
# What one repeat shows: its symbol and what it means.
SYMBOLS = {
    rules.HIGHER: ("▲", "Higher than {control}: the likely range (95%) leaves out 0."),
    rules.LOWER: ("▼", "Lower than {control}: the likely range (95%) leaves out 0."),
    rules.ALMOST_NONE: ("○", f"Almost no difference (below {rules.SMALL_D:g} SD)."),
    rules.NOT_SURE: (
        "?",
        (
            "Not sure: the likely range holds 0 and larger differences. ↑: the mean is higher than "
            "that of {control}, ↓: lower. Repeats that agree can still be reproducible together."
        ),
    ),
    rules.NOT_JUDGED: ("–", f"Fewer than {rules.MIN_FIELDS} fields in this repeat."),
}
WHOLE_SYMBOLS = {
    rules.HIGHER: "Shifted away from {control}, in the direction of the other repeats.",
    rules.LOWER: "Shifted away from {control}, in another direction than the other repeats.",
}
# The size of a reproducible difference (``ResultAnswers.table``, ``change``): how it starts, its
# sign in the legend and what it means.
CHANGES = (
    ("×", "×", "The mean of the condition, divided by the mean of {control}."),
    (
        ("+", "-"),
        "+ or -",
        "The mean of the condition minus the mean of {control}, in the unit of the feature.",
    ),
)
# Words of the table that need a line in its legend.
RESULT_NOTES = {
    rules.DISAGREE: "Two repeats go in opposite directions. One of them can be “?”.",
    rules.SIZE_DIFFERS: "One repeat shows the difference (▲ or ▼), another almost none (○).",
}
FOLLOW_NOTES = {
    rules.FOLLOW_FIRST: (
        f"The clearest now: seen, {rules.FOLLOW_SD:g} SD or more. With 2 repeats: seen in both."
    ),
    rules.FOLLOW: "Seen now, but smaller, or in one of 2 repeats.",
    rules.LOOK_AGAIN: "Not clear yet: one more repeat can change the answer.",
}
ANSWERS = {
    rules.REPRODUCIBLE: "Reproducible",
    "together": "Together, the repeats agree. Reproducible",
    "most": "Reproducible, in {way} of {repeats}",
    rules.DISAGREE: "The repeats go in different directions",
    rules.SIZE_DIFFERS: "The size differs between repeats",
    rules.SEEN: "Seen in {seen} of {judged}",
    rules.NOT_SEEN: "Not seen",
    rules.NOT_REPRODUCIBLE: "Not reproducible",
    rules.NOT_KNOWN: "Not known",
    rules.ONE_VALUE: "Not known: the same value in every {one}",
}
# What to add: every other advice is said in the words of the rules.
ADD = {
    "five fields": f"Fields: at least {rules.MIN_FIELDS} for each condition in each repeat",
    "fields": "Fields: about {n} {place} (you have {have})",
    "many fields": f"Fields: more than {rules.PRACTICAL} times those you have",
    "guide": "Repeats: {guide} in all",
    "repeats": "Repeats: about {n} in all (you have {have})",
    "more repeats": "More repeats. How many is not known",
    "many repeats": "Very many repeats would be needed ({n} in all)",
    "wells": "More wells in the next repeats (you have {have}): {reason}",
}
# ``{of}``: how many results. " for 6 features" in a full line, ": 6 features" at the end of a brief
# one (``{end}``), where the reasons are left out.
LINES = {
    "every": "{advice}.{rest}",
    "some": "{advice}{of}{end}.{rest}",
    "fields": "More fields {place}{of} (about {numbers}){end}.",
    "some fields": f"More fields {{place}}{{of}} (about {{numbers}}; more than "
    f"{rules.PRACTICAL} times for {{left}}){{end}}.",
    "many fields": f"More fields {{place}}{{of}} (more than {rules.PRACTICAL} times){{end}}.",
    "wells": "More wells in the next repeats{of}{reason}{end}.",
    "planned": "More repeats{of} (with {n} in all, about {reached} reproducible){end}.",
    "planned, all": "More repeats{of} (about {n} in all){end}.",
    "planned, none": "More repeats{of} (more than {n} in all){end}.",
    "repeats": "More repeats{of} (about {numbers} in all){end}.",
    "some repeats": "More repeats{of} (about {numbers} in all; not known for {left}){end}.",
    "more repeats": "More repeats{of} (how many is not known){end}.",
    "very many, every": "Very many repeats would be needed ({numbers} in all).",
    "very many, some": "Very many repeats would be needed{of} ({numbers} in all){end}.",
    "follow": "Clearest so far, to follow first: {names}.",
    "shown": f"{capital(rules.NOTHING)}.",
}
# An advice whose first words are not enough for a brief line.
BRIEF = {rules.REPEATS_VARY: "The number of repeats is not known"}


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
    return words(ANSWERS[kind], seen=row.seen, judged=judged, way=row.same_way, repeats=held)


def add(words: Words, row: Any) -> list[str]:
    """What to add for one result, a line each."""
    said = []
    for what in row.advice.split("; "):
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
            kind, values = "wells", {"have": row.wells, "reason": _why_wells([row.same_direction])}
        said.append(words(ADD[kind], **values) if kind else capital(about(what, row.condition)))
    return [*said, capital(row.follow)] if row.follow else said


def _why_wells(same: Iterable[Any]) -> str:
    """Why more wells are advised, of results whose repeats go the ``same`` way or not."""
    reasons = [rules.WELLS_DIFFER if way else rules.DIRECTION_CHANGES for way in same]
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
    ``most``: only the so many advices that concern most results."""
    given = rows["advice"].str.split("; ")
    held = {w: rows[given.map(lambda all_, w=w: w in all_).astype(bool)] for w in rules.ADVICE}
    held = {what: own for what, own in held.items() if what != rules.NOTHING and len(own)}
    first = sorted(held, key=lambda what: -len(held[what]))[:most]
    said = [
        _advice(words, what, own, rows, word, planned, brief)
        for what, own in held.items()
        if what in first
    ]
    follow = rows[rows["follow_first"].astype(bool)]
    if len(follow) and word == "feature" and most is None:
        said.append(words(LINES["follow"], names=names(follow["feature"])))
    if given.map(lambda all_: all_[0] == rules.NOTHING).all():
        said.insert(0, LINES["shown"])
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
    if repeats and len(known) and np.isfinite(planned):
        reached = int((own["repeats_needed"] <= planned).sum())
        kind = "planned" + {0: ", none", len(own): ", all"}.get(reached, "")
        return kind, values | {"n": f"{planned:.0f}", "reached": reached}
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
    advice = capital(about(what, own["condition"].iloc[0]))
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
        values["reason"] = "" if brief else f": {_why_wells(own['same_direction'])}"
    if what == rules.TOO_MANY:
        kind, values["numbers"] = f"very many, {kind}", _many(own["repeats_needed"])
    if brief:
        values["advice"] = BRIEF.get(what) or advice.split(". ")[0].split(": ")[0]
    elif ". " in advice:  # the count stands before the note
        values["advice"], rest = advice.split(". ", 1)
        values["rest"] = f" {rest}."
    return words(LINES[kind], **values)
