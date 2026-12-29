"""“Are there distinct groups?” and “Do some fields hold a new kind?” (private; ``answers``)."""

from __future__ import annotations

from ..._wording import count
from .words import Words

TITLE = "Are there distinct groups of {many}?"
GENERAL = (
    "{Many} that are alike are put in groups, whatever their condition. All groups are "
    "exploratory. The number of groups can change with more {many} or more repeats."
)
# Above the table of the groups; each other sentence only where it is true of the table.
TABLE = (
    "Each row is one group: its size, the features that define it, where it is, and the condition "
    "where its share differs most from the control, with any other one with p ≤ 0.05 (without a "
    "control: its share in each condition). P1, when it is there, is all the rest: not a group. A "
    "group can be a real state, the effect of a condition, or a technical difference (staining, "
    "imaging, handling)."
)
IMAGES = "Open the images of a group before you use it."
ONE_IMAGE = "“All in one image”: the image can be the reason. Look at it first."
NONE_APART = (
    "“No group stands clearly apart”: the groups pass into one another, and the share of no group "
    "differs from the control with p ≤ 0.05. A small or weak group can still be in the table."
)
ONE_REPEAT = (
    "When nearly all of the {many} of a group come from one repeat, a technical difference can be "
    "the reason: choose the repeat in “Highlight”, above the map."
)
MIDDLE = (
    "The shares are those of the repeat in the middle, which is named. With 2 or 4 repeats, they "
    "are the mean of the two in the middle."
)
TOO_FEW = (
    "⚠️ “Too few {many}”: the condition has fewer than 5 {many} in the group, and fewer than 5 "
    "were expected. Chance alone can give this result. {Image} more {many} of this condition to be "
    "sure."
)
SEVERAL = (
    "The groups are searched in each feature table, so one {one} can be in more than one group."
)
ASSUMES = "The measured features can tell such groups apart. Other features can give other groups."
ANSWERS = {
    "few features": "Not known: at least 2 features are needed.",
    "few": "Not known: too few {many}.",
    "missing": "Not known: every {one} misses a value.",
    "none": "No group found.",
    "found": "{groups} (exploratory).",
    "none apart": "No group stands clearly apart ({groups} listed, exploratory).",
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
