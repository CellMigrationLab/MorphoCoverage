"""“Any issues with your images?” (private; ``answers``): what preprocessing found."""

from __future__ import annotations

from ..._style import Status
from ..._wording import count
from .words import Words

TITLE = "Any issues with your images?"
GENERAL = (
    "The preprocessing program checks the images and the outlines drawn on them. A problem here "
    "can create a false difference or hide a real one."
)
TABLE = "What was found, where, and what to do."
ASSUMES = "Only the listed signs were checked."
ANSWERS = {
    "not known": (
        "Not known: preprocessing was not run, or its results were not found. Details say how to "
        "run it."
    ),
    "to check": "To check: {things}.",
    "nothing": "Nothing to check.",
    "unchecked": "Not everything could be checked: see Details.",
}
WORDS = {
    Status.OK: "Nothing to check",
    Status.PROBLEM: "Check first",
    Status.CAUTION: "To check",
    Status.NOT_ASSESSED: "Not known",
}


def answer(words: Words, found: int | None, unchecked: bool = False) -> tuple[Status, str]:
    """The answer; ``found``: how many things preprocessing found (None: not known)."""
    if found is None:
        return Status.NOT_ASSESSED, ANSWERS["not known"]
    kind = "to check" if found else "nothing"
    said = words(ANSWERS[kind], things=count(found, "thing"))
    status = Status.CAUTION if found else Status.OK
    return status, f"{said} {ANSWERS['unchecked']}" if unchecked else said
