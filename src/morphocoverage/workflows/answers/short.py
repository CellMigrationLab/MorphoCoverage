"""“In short” (private; ``answers``): one row for each condition, in the words of the sections."""

from __future__ import annotations

from ..._wording import count, listing
from . import conditions, enough, plan
from .words import Words

TITLE = "In short"
GENERAL = (
    "Each answer is explained in its own section. “No” in the first column does not show that "
    "there is no effect. “{Imaged} enough” is about fields: you can have enough fields and still "
    "need more repeats."
)
HEADS = ("Reproducible difference from {control}?", "{Imaged} enough?", "What should I add?")
ANSWERS = {"first": "To check first: {things}.", "next": "Next experiment: {next}"}
THINGS = {
    "images": ("thing in the images", "things in the images"),
    "fields": ("field", "fields"),
    "tables": ("thing in the tables", "things in the tables"),
}


def row(words: Words, group: conditions.Group) -> tuple[str, str, str]:
    """The three answers of one condition."""
    kind = "embedding" if group.whole else "feature"
    return (
        conditions.short(words, group),
        enough.line(words, group.rows, kind),
        plan.line(words, group.rows, kind),
    )


def first(images: int, fields: int, tables: int) -> list[tuple[str, str]]:
    """What to check before the answers are trusted: ``(kind, "3 fields")``."""
    found = (("images", images), ("fields", fields), ("tables", tables))
    return [(kind, count(n, *THINGS[kind])) for kind, n in found if n]


def first_line(images: int, fields: int, tables: int) -> str:
    """``first`` in a line; empty when there is nothing to check."""
    things = [said for _, said in first(images, fields, tables)]
    return ANSWERS["first"].format(things=listing(things, 3)) if things else ""
