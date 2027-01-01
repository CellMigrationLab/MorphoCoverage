"""“Are there distinct groups?” and “Do some fields hold a new kind?” (private; ``answers``)."""

from __future__ import annotations

from ..._wording import count
from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("groups")


def answer(words: Words, state: str, groups: int = 0) -> str:
    """The answer; ``state``: a key of ``ANSWERS``."""
    return words(TEXT.answers[state], groups=count(groups, "group"))


def about(normalize: str | None, maps: str) -> str:
    """How the groups were searched; with several views of the values on ``maps`` (their markup),
    which one shows the values searched (``normalize``: the setting of the report)."""
    if 'data-key="values"' not in maps:
        return TEXT.general
    view = "Raw" if normalize is None else "Normalised"
    return f"{TEXT.general} {TEXT.found_on.format(view=view)}"


def new_kind(
    words: Words, listed: int, held: int, informative: bool = True, every: bool = True
) -> str:
    """How many fields are listed for a new kind, and how many observations of it they ``held``
    in all; ``every``: no group was too small to look in."""
    if not listed:
        return TEXT.new_answers["few" if not informative else "none" if every else "some"]
    cells = count(held, words("{one}"), words("{many}"))
    return words(TEXT.new_answers["listed"], fields=count(listed, "field"), held=cells)
