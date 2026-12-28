"""“Is the difference seen, and what should I add?” (private; ``answers``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..._wording import count
from ...sampling_unit import result_rules as rules
from .compared import why_not_result
from .words import Words, about, capital, names

TITLE = "Is the difference from the control seen, and what should I add?"
GENERAL = (
    "The result, then what to add. Before you add repeats, compare the repeats {compare}: if one "
    "differs from the others, find out why first. The numbers are a guide: they assume that the "
    "next repeats are like these. Each new repeat needs its own control."
)
# Above the table, when it shows a symbol for each repeat.
EACH_REPEAT = (
    "One symbol for each repeat. “Seen” counts fields: one repeat shows the difference, also when "
    "other fields are drawn. A result can be seen in every repeat and not be reproducible, when "
    "its size varies. It can be reproducible with “?”, when all repeats give almost the same "
    "difference."
)
ASSUMES = (
    "The repeats are independent experiments. “Not seen” does not show that there is no effect."
)
# What one repeat shows: its symbol and what it means.
SYMBOLS = {
    rules.HIGHER: ("▲", "Higher than {control}: the likely range (95%) leaves out 0."),
    rules.LOWER: ("▼", "Lower than {control}: the likely range (95%) leaves out 0."),
    rules.ALMOST_NONE: ("○", f"Almost no difference (below {rules.SMALL_D:g} SD)."),
    rules.NOT_SURE: ("?", "Not sure: the likely range holds 0 and larger differences."),
    rules.NOT_JUDGED: ("–", f"Fewer than {rules.MIN_FIELDS} fields in this repeat."),
}
WHOLE_SYMBOLS = {
    rules.HIGHER: "Shifted away from {control}, in the direction of the other repeats.",
    rules.LOWER: "Shifted away from {control}, in another direction than the other repeats.",
}
ANSWERS = {
    rules.REPRODUCIBLE: "Reproducible",
    rules.DISAGREE: "The repeats disagree",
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
}
LINES = {
    "every": "{advice}.",
    "some": "{advice} for {of}.{rest}",
    "repeats": "More repeats for {of} (about {least} to {most} in all).",
    "same repeats": "More repeats for {of} (about {least} in all).",
    "three": f"Repeats: at least {rules.PLANNED_REPEATS} in all.",
    "follow": "Follow first: {names}.",
    "nothing": "Nothing to add to show these differences.",
}


def result(words: Words, row: Any) -> str:
    """What the repeats show of one result."""
    judged = count(int(row.repeats_judged), "repeat")
    if row.compared == rules.FEW_DONORS:
        return why_not_result(words, row).removesuffix(".")
    kind = rules.ONE_VALUE if row.advice == rules.ONE_VALUE else row.result
    return words(ANSWERS[kind], seen=row.seen, judged=judged)


def add(words: Words, row: Any) -> list[str]:
    """What to add for one result, a line each."""
    said = []
    for what in row.advice.split("; "):
        kind, values = "", {}
        if what == rules.FIVE_FIELDS:
            kind = "five fields"
        elif what == rules.MORE_FIELDS:
            kind = "fields" if np.isfinite(row.fields_needed) else "many fields"
            values = {"n": f"{row.fields_needed:.0f}", "have": f"{row.fields_per_well:.0f}"}
        elif what == rules.MORE_REPEATS and row.repeats_guide:
            kind, values = "guide", {"guide": row.repeats_guide}
        elif what == rules.MORE_REPEATS:
            kind = "repeats" if np.isfinite(row.more_repeats) else "more repeats"
            values = {"n": f"{row.repeats + row.more_repeats:.0f}", "have": row.repeats}
        said.append(words(ADD[kind], **values) if kind else capital(about(what, row.condition)))
    return [*said, capital(row.follow)] if row.follow else said


def line(words: Words, rows: pd.DataFrame, word: str = "feature") -> str:
    """What to add for the results ``rows`` of one condition: each advice once, in the order of
    the rules, and for how many of them."""
    given = rows["advice"].str.split("; ")
    said = []
    for what in rules.ADVICE:
        own = rows[given.map(lambda all_, w=what: w in all_).astype(bool)]
        if what != rules.NOTHING and len(own):
            said.append(_advice(words, what, own, rows, word))
    if len(follow := rows[rows["follow_first"].astype(bool)]) and word == "feature":
        said.append(words(LINES["follow"], names=names(follow["feature"])))
    if not said or said == [f"{capital(rules.TWO_WELLS)}."]:
        said.insert(0, LINES["nothing"])
    return " ".join(said)


def _advice(words: Words, what: str, own: pd.DataFrame, rows: pd.DataFrame, word: str) -> str:
    """The advice ``what`` for the results ``own``, of the condition's ``rows``."""
    advice = capital(about(what, own["condition"].iloc[0]))
    values: dict[str, Any] = {"advice": advice, "of": count(len(own), word), "rest": ""}
    kind = "every" if len(own) == len(rows) or what == rules.TWO_WELLS else "some"
    if what == rules.MORE_REPEATS:
        if rows["repeats"].max() < rules.PLANNED_REPEATS:
            return LINES["three"]
        total = (own["repeats"] + own["more_repeats"]).dropna()
        if len(total) and np.isfinite(total).all():
            least, most = int(total.min()), int(total.max())
            values |= {"least": least, "most": most}
            kind = "same repeats" if least == most else "repeats"
    if kind == "some" and ". " in advice:  # the count stands with the advice, not after its note
        values["advice"], rest = advice.split(". ", 1)
        values["rest"] = f" {rest}."
    return words(LINES[kind], **values)
