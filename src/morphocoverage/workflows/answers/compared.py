"""Can a condition be compared with its control? (private; ``answers``)

The one rule that every section reads (``result_rules.compared``) and its answers.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ...sampling_unit import result_rules as rules
from .words import Words, about

ONE_CONDITION, NO_CONTROL = "one condition", "no control"
ANSWERS = {
    ONE_CONDITION: "Only one condition: nothing to compare.",
    NO_CONTROL: "Not known: name your control and run the report again.",
    rules.FEW_DONORS: "Not known: {donors} and {control} donors, at least 3 each are needed.",
    rules.UNSHARED: "Not known: no repeat holds both the condition and its control.",
    rules.FEW_REPEATS: (
        "Not known: {repeats} hold both the condition and its control, at least 3 are needed."
    ),
}


def nothing_compared(words: Words, conditions: int) -> str:
    """Why a report compares nothing."""
    return words(ANSWERS[ONE_CONDITION if conditions < 2 else NO_CONTROL])


def why_not(words: Words, rows: pd.DataFrame) -> str:
    """Why the condition of ``rows`` (``ResultAnswers.table``) cannot be compared with its
    control; empty when it can."""
    row: Any = next(rows.sort_values("repeats", ascending=False).itertuples())
    if row.compared in (rules.COMPARED, rules.DONORS):
        return ""
    repeats = "1 repeat" if row.repeats == 1 else f"{row.repeats} repeats"
    said = words(
        ANSWERS[row.compared], repeats=repeats, donors=row.donors, control=row.control_donors
    )
    return about(said.replace("1 repeat hold ", "1 repeat holds "), row.condition)
