"""“In short” (private; ``answers``): one row for each condition, in the words of the sections."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from ..._wording import count, listing
from ...sampling_unit import result_rules as rules
from ...sampling_unit._text_bank import section
from ...statistics import ALPHA
from . import conditions, enough, plan
from .words import Words, of

TEXT = section("short")

MOST = 3  # advices of one condition; the others are in Details


def row(
    words: Words, group: conditions.Group, planned: float, *, full: bool = False
) -> tuple[str, str, list[str]]:
    """The three answers of one condition, or ``full``, with the names and every advice;
    ``planned``: the repeats of the next experiment."""
    most, differs = None if full else MOST, conditions.short(words, group, named=full)
    return (
        # What to write in the settings is in Details.
        differs if full else f"{differs.split('. ')[0].removesuffix('.')}.",
        enough.line(words, group.rows, group.word),
        plan.lines(words, group.rows, group.word, planned, brief=True, most=most),
    )


def first_line(words: Words, found: Mapping[str, int], per_field: int = 0) -> str:
    """What to check before the answers are trusted, from how many of each of ``THINGS`` were
    ``found`` and the conditions whose fields hold far more or fewer observations than their
    control's (``per_field``); empty when there is nothing to check."""
    things = [count(n, *TEXT.things[kind]) for kind, n in found.items() if n]
    if per_field:
        things.append(words(TEXT.per_field, conditions=count(per_field, "condition")))
    return TEXT.answers["first"].format(things=listing(things, len(things))) if things else ""


def by_chance(words: Words, table: pd.DataFrame | None) -> str:
    """How many comparisons of ``ResultAnswers.table`` are reproducible, and how many would be at
    most, on average, if nothing differed (owner, 31 December 2026). It informs and changes no
    result. Empty without two tested comparisons: with fewer than 3 repeats nothing is tested.

    ``ALPHA`` of the comparisons with a p across repeats is an upper limit: a reproducible result
    has that p at or below ``ALPHA``, and the randomization test, where it was run, must pass too.
    """
    if table is None:
        return ""
    tested = table[table["compared"].isin((rules.COMPARED, rules.DONORS)) & table["p"].notna()]
    if len(tested) < 2:
        return ""
    yes, most = int(tested["result"].eq(rules.REPRODUCIBLE).sum()), ALPHA * len(tested)
    # Half up, and never "about 0".
    expected = TEXT.expected["none" if most < 1 else "some"].format(number=f"{int(most + 0.5):,}")
    said = TEXT.answers["chance, unpaired" if conditions.unpaired(tested) else "chance"]
    return words(said, **of(yes, len(tested), "tested comparison"), expected=expected)
