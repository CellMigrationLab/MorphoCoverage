"""“Any issues with your images?” (private; ``answers``): what preprocessing found."""

from __future__ import annotations

from ..._style import Status
from ..._wording import count
from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("images")


def answer(words: Words, found: int | None, unchecked: bool = False) -> tuple[Status, str]:
    """The answer; ``found``: how many things preprocessing found (None: not known)."""
    if found is None:
        return Status.NOT_ASSESSED, TEXT.answers["not known"]
    kind = "to check" if found else "nothing"
    said = words(TEXT.answers[kind], things=count(found, "thing"))
    status = Status.CAUTION if found else Status.OK
    return status, f"{said} {TEXT.answers['unchecked']}" if unchecked else said
