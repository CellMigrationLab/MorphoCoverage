"""“In short” (private; ``answers``): one row for each condition, in the words of the sections."""

from __future__ import annotations

from collections.abc import Mapping

from ..._integrity_text import COPIES
from ..._wording import count, listing
from . import conditions, enough, plan
from .words import Words

TITLE = "In short"
GENERAL = "Each answer is explained in its own section, the full table is in Details."
MOST = 2  # advices of one condition; the others are in Details
TABLE = (
    "“No” in the first column does not show that there is no effect. “{Imaged} enough” is about "
    "fields: you can have enough fields and still need more repeats. A feature can be counted more "
    "than once in the last column."
)
HEADS = ("Reproducible difference from {control}?", "{Imaged} enough?", "What should I add?")
ANSWERS = {
    "first": "To check first: {things}.",
    "next": "Next experiment: {next}",
}
THINGS = {
    "images": ("thing in the images", "things in the images"),
    "copies": COPIES,
    "fields": ("field", "fields"),
    "tables": ("thing in the tables", "things in the tables"),
}
PER_FIELD = "the number of {many} per field in {conditions}"


def row(
    words: Words, group: conditions.Group, planned: float, *, full: bool = False
) -> tuple[str, str, list[str]]:
    """The three answers of one condition, or ``full``, with the names and every advice;
    ``planned``: the repeats of the next experiment."""
    most = None if full else MOST
    return (
        conditions.short(words, group, named=full),
        enough.line(words, group.rows, group.word),
        plan.lines(words, group.rows, group.word, planned, brief=True, most=most),
    )


def first_line(words: Words, found: Mapping[str, int], per_field: int = 0) -> str:
    """What to check before the answers are trusted, from how many of each of ``THINGS`` were
    ``found`` and the conditions whose fields hold far more or fewer observations than their
    control's (``per_field``); empty when there is nothing to check."""
    things = [count(n, *THINGS[kind]) for kind, n in found.items() if n]
    if per_field:
        things.append(words(PER_FIELD, conditions=count(per_field, "condition")))
    return ANSWERS["first"].format(things=listing(things, len(things))) if things else ""
