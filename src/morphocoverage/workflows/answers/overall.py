"""“Do the conditions look different overall?” (private; ``answers``): the map, the neighbours and
the distances between conditions."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._wording import count, percent
from ...separation import K
from ...statistics import ALPHA
from .words import Words

TITLE = "Do the conditions look different overall?"
GENERAL = (
    "One dot is one {one}. Dots close together are similar in the two directions shown. Use "
    "“Highlight” to see the repeats: if they separate, staining or imaging can be the reason. A "
    "map is not a test."
)
NEIGHBOURS = (
    f"The bar is the share of {{a}} {{one}}'s {K} closest neighbours that come from its own "
    "condition, in the same repeat. The line is the share that chance gives. Compare a bar with "
    "its own line and with the bar of the control: a condition with few {many} has a shorter bar, "
    "and a bar can pass its line because another condition is far away."
)
SIMILAR_TITLE = "Which conditions are more similar to each other?"
DISTANCES = (
    "How far apart two conditions are over all the features together. The distance says how much, "
    "p says how reproducible: a small distance can have a small p. “Do the conditions differ?” "
    "looks at each feature alone, so its answer can differ."
)
ASSUMES = "The measured features describe the {many} well."
ANSWERS = {
    "neighbours": (
        "{share} of {a} {one}'s closest neighbours are from its own condition. By chance: {chance}."
    ),
    "unshared": "Not known: the conditions share no repeats.",
    "few fields": ("Not known: at least 2 fields for each condition in each repeat are needed."),
    "distances": "Closest: {close} ({near}). Furthest: {far} ({most}).",
    "pairs": "{n} of {of} with at least 3 repeats {are} reproducibly different.",
    "no pairs": "Reproducible: not known, at least 3 repeats are needed.",
    "left out": "{n} {what} {are} not on the map: {reason}.",
}


def left_out(words: Words, n: int) -> str:
    """Which observations have no dot."""
    what, are = (words("{one}"), "is") if n == 1 else (words("{many}"), "are")
    return words(ANSWERS["left out"], n=f"{n:,}", what=what, are=are, reason="a value is missing")


def neighbours(words: Words, share: float, chance: float) -> str:
    """The share of the closest neighbours of its own condition, and what chance gives."""
    return words(ANSWERS["neighbours"], share=percent(share), chance=percent(chance))


def similar(words: Words, found: Any, shared: bool = True) -> str:
    """The closest and the furthest pair in one repeat, and how many pairs differ
    (``_condition_similarity.Similarity``; None: not compared)."""
    if not shared:
        return ANSWERS["unshared"]
    pairs = [] if found is None else found.pairs()
    if not pairs:
        return ANSWERS["few fields"]
    named = [" and ".join(str(found.conditions[i]) for i in pair) for pair in (pairs[0], pairs[-1])]
    far = [f"{found.distance[pair]:.2f}" for pair in (pairs[0], pairs[-1])]
    said = words(ANSWERS["distances"], close=named[0], near=far[0], far=named[1], most=far[1])
    tested = [found.p_repeats[p] for p in pairs if np.isfinite(found.p_repeats[p])]
    if not tested:
        return f"{said} {ANSWERS['no pairs']}"
    n = sum(p <= ALPHA for p in tested)
    of = f"the {count(len(tested), 'pair')}"
    return f"{said} {words(ANSWERS['pairs'], n=n, of=of, are='is' if n == 1 else 'are')}"
