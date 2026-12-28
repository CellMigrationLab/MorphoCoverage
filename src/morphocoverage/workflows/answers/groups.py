"""“Are there distinct groups?” and “Do some fields hold a new kind?” (private; ``answers``)."""

from __future__ import annotations

from ..._wording import count
from .words import Words

TITLE = "Are there distinct groups of {many}?"
GENERAL = (
    "{Many} that are alike are put in groups, whatever their condition. Each row of the table is "
    "one group: its size, the features that define it, the fields and repeats that hold it, and "
    "the condition where its share differs most from the control (without a control: its share in "
    "each condition). One {one} can be in more than one group. A group can be a real state, the "
    "effect of a condition, or a difference in staining or imaging. When nearly all of its {many} "
    "come from one repeat, staining or imaging can be the reason. Before you use it, colour the "
    "map by repeat, then open its images. All groups are exploratory."
)
ASSUMES = "The measured features can tell such groups apart. Other features can give other groups."
ANSWERS = {
    "few features": "Not known: at least 2 features are needed.",
    "few": "Not known: too few {many}.",
    "missing": "Not known: every {one} misses a value.",
    "none": "No group found.",
    "found": "{groups} (exploratory).",
    "one cloud": "No group stands clearly apart ({groups} listed, exploratory).",
}

NEW_TITLE = "Do some fields hold a new kind of {one}?"
NEW_GENERAL = (
    "A listed field holds at least 3 similar {many} that no other field shows. Some fields are "
    "listed by chance."
)
NEW_ANSWERS = {
    "few": "Not known: too few fields.",
    "none": "No field listed.",
    "listed": "{fields} listed.",
    "chance": "{fields} listed. By chance: about {chance}.",
}


def answer(words: Words, state: str, groups: int = 0) -> str:
    """The answer; ``state``: a key of ``ANSWERS``."""
    return words(ANSWERS[state], groups=count(groups, "group"))


def new_kind(words: Words, listed: int, chance: float | None, informative: bool = True) -> str:
    """How many fields are listed for a new kind, and how many chance gives (None: not known)."""
    if not listed:
        return NEW_ANSWERS["none" if informative else "few"]
    kind = "listed" if chance is None else "chance"
    return words(NEW_ANSWERS[kind], fields=count(listed, "field"), chance=f"{chance or 0:.0f}")
