"""“Your dataset at a glance” (private; ``answers``): the closest neighbours, the map and the
distances between conditions, a question each."""

from __future__ import annotations

from typing import Any

from ..._wording import count, percent
from ...sampling_unit._condition_similarity import MIN_CONDITIONS, MIN_FIELDS
from ...sampling_unit.contrast_repeats import MIN_REPEATS
from ...separation import K
from .words import Words

TITLE = "Your dataset at a glance"
NEIGHBOURS_TITLE = "Do the conditions look different overall?"
MAP_TITLE = "Which {many} are alike?"
MAP = (
    "One dot is one {one}. Dots close together are similar in the two directions shown. A map is "
    "not a test."
)
REPEATS = (
    "Use “Highlight” to see the repeats: if they separate, staining or imaging can be the reason."
)
NEIGHBOURS = (
    f"The bar is the share of {{a}} {{one}}'s {K} closest neighbours that come from its own "
    "condition, in the same repeat. The line is the share that chance gives."
)
NEIGHBOURS_READ = (
    "Compare a bar with its own line "
    "and with the bar of the control: a condition with few {many} has a shorter bar, and a bar "
    "can pass its line because another condition is far away."
)
SIMILAR_TITLE = "Which conditions are more similar to each other?"
DISTANCES = (
    "How far apart two conditions are over all the features together. The distance says how much, "
    "p says how sure it is that they are apart."
)
DISTANCES_READ = (
    "A small distance can have a small p. A small p does not show that the difference is the "
    "same in each repeat: other features can differ each "
    "time. “Do the features differ between conditions?” looks at each feature alone, and at its "
    "direction, so its "
    "answer can differ."
)
ASSUMES = "The measured features are enough to describe the {many}."
ANSWERS = {
    "neighbours": (
        "{share} of {a} {one}'s closest neighbours are from its own condition. By chance: {chance}."
    ),
    "unshared": "Not known: the conditions share no repeats.",
    "few fields": (
        f"Not known: at least {MIN_FIELDS} fields for each condition in each repeat are needed."
    ),
    "distances": "{where}Closest: {close} ({near}). Furthest: {far} ({most}).",
    "pairs": (
        f"{{n}} of {{of}} with at least {MIN_REPEATS} repeats {{are}} further apart than chance "
        "across the repeats."
    ),
    "no pairs": f"Reproducible: not known, at least {MIN_REPEATS} repeats are needed.",
    "left out": "{n} {what} {are} not on the map: {reason}.",
}


def left_out(words: Words, n: int) -> str:
    """Which observations have no dot."""
    what, are = (words("{one}"), "is") if n == 1 else (words("{many}"), "are")
    return words(ANSWERS["left out"], n=f"{n:,}", what=what, are=are, reason="a value is missing")


def neighbours(words: Words, share: float, chance: float) -> str:
    """The share of the closest neighbours of its own condition, and what chance gives."""
    return words(ANSWERS["neighbours"], share=percent(share), chance=percent(chance))


def similar(words: Words, alike: Any) -> str:
    """The closest and the furthest pair in one repeat, and how many pairs differ (``alike``:
    ``_similarity.ConditionsAlike``)."""
    found = alike.found
    if found is None and alike.conditions < MIN_CONDITIONS:
        return ""
    if not alike.matched:
        return ANSWERS["unshared"]
    pairs = [] if found is None else found.pairs()
    if not pairs:
        return ANSWERS["few fields"]
    named = [" and ".join(str(found.conditions[i]) for i in pair) for pair in (pairs[0], pairs[-1])]
    far = [f"{found.distance[pair]:.2f}" for pair in (pairs[0], pairs[-1])]
    where = "In the same repeats. " if found.through.any() else ""
    said = words(
        ANSWERS["distances"], where=where, close=named[0], near=far[0], far=named[1], most=far[1]
    )
    n, tested = found.reproducible()
    if not tested:
        return f"{said} {ANSWERS['no pairs']}"
    of = f"the {count(tested, 'pair')}"
    return f"{said} {words(ANSWERS['pairs'], n=n, of=of, are='is' if n == 1 else 'are')}"
