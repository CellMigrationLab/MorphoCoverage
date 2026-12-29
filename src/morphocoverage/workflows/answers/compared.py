"""Can a condition be compared with its control? (private; ``answers``)

The one rule that every section reads (``result_rules.compared``) and its answers.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ...sampling_unit import result_rules as rules
from ...sampling_unit.contrast_repeats import MIN_REPEATS
from .words import Words, about

ONE_CONDITION, NO_CONTROL = "one condition", "no control"
ANSWERS = {
    ONE_CONDITION: "Only one condition: nothing to compare.",
    NO_CONTROL: (
        "Not known: no control was named.{pairs} For one answer for each condition, name your "
        "control and run the report again."
    ),
    rules.FEW_DONORS: (
        f"Not known: {{donors}} and {{control}} donors, at least {MIN_REPEATS} each are needed."
    ),
    rules.SHARED_DONOR: (
        "Not known: a donor is in both the condition and its control. Check the column "
        "repeat_group, or do not declare different donors."
    ),
    rules.UNSHARED: (
        f"Not known: {rules.NO_SHARED}. If the repeats are different patients or animals, declare "
        'design = "unpaired".'
    ),
    rules.UNMATCHED: f"Not known: {rules.NOT_MATCHED}. Check the column repeat_group.",
    **{
        code: f"Not known: {said}. The difference can come from the gel."
        for code, said in rules.GELS_SAID.items()
    },
    rules.FEW_REPEATS: (
        f"Not known: {{repeats}} both the condition and its control, at least {MIN_REPEATS} are "
        "needed."
    ),
}


def nothing_compared(words: Words, conditions: int) -> str:
    """Why a report compares nothing."""
    pairs = " The figures of the features compare every two conditions." if words.plotted else ""
    return words(ANSWERS[ONE_CONDITION if conditions < 2 else NO_CONTROL], pairs=pairs)


def why_not(words: Words, rows: pd.DataFrame) -> str:
    """Why the condition of ``rows`` (``ResultAnswers.table``) cannot be compared with its
    control; empty when it can."""
    return why_not_result(words, next(rows.sort_values("repeats", ascending=False).itertuples()))


def why_not_result(words: Words, row: Any) -> str:
    """The same for one result, a row of that table."""
    if row.compared in (rules.COMPARED, rules.DONORS):
        return ""
    repeats = "1 repeat holds" if row.repeats == 1 else f"{row.repeats} repeats hold"
    said = words(
        ANSWERS[row.compared], repeats=repeats, donors=row.donors, control=row.control_donors
    )
    return about(said, row.condition)
