"""“In short” (private; ``answers``): one row for each condition, in the words of the sections."""

from __future__ import annotations

from collections.abc import Mapping

from ..._wording import count, listing
from ...sampling_unit._text_bank import section
from . import conditions, enough, plan
from .words import Words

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
