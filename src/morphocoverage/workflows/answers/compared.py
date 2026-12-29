"""Can a condition be compared with its control? (private; ``answers``)

The one rule that every section reads (``result_rules.compared``) and its answers.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from .words import Words, about

TEXT = section("compared")

ONE_CONDITION, NO_CONTROL = "one condition", "no control"


def nothing_compared(words: Words, conditions: int) -> str:
    """Why a report compares nothing."""
    pairs = " The figures of the features compare every two conditions." if words.plotted else ""
    return words(TEXT.answers[ONE_CONDITION if conditions < 2 else NO_CONTROL], pairs=pairs)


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
        TEXT.answers[row.compared], repeats=repeats, donors=row.donors, control=row.control_donors
    )
    return about(said, row.condition)
