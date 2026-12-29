"""“Are there distinct groups?” and “Do some fields hold a new kind?” (private; ``answers``)."""

from __future__ import annotations

from ..._wording import count
from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("groups")


def answer(words: Words, state: str, groups: int = 0) -> str:
    """The answer; ``state``: a key of ``ANSWERS``."""
    return words(TEXT.answers[state], groups=count(groups, "group"))


def new_kind(
    words: Words, listed: int, chance: float | None, informative: bool = True, every: bool = True
) -> str:
    """How many fields are listed for a new kind, and how many chance gives (None: not known);
    ``every``: no group was too small to look in."""
    if not listed:
        return TEXT.new_answers["few" if not informative else "none" if every else "some"]
    kind = "listed" if chance is None else "chance"
    return words(TEXT.new_answers[kind], fields=count(listed, "field"), chance=f"{chance or 0:.0f}")
