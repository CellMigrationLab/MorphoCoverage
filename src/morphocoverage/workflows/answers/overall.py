"""“Your dataset at a glance” (private; ``answers``): the closest neighbours, the map and the
distances between conditions, a question each."""

from __future__ import annotations

from typing import Any

from ..._wording import count, percent
from ...sampling_unit._condition_similarity import MIN_CONDITIONS
from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("overall")


def map_about(merged: bool, seen: Any) -> str:
    """What the map shows: whether near dots are ``merged``, and how to see the repeats when the
    overview ``seen`` has several."""
    several = seen is not None and (seen.counts.get("repeats") or 0) > 1
    about = TEXT.map_merged if merged else TEXT.map
    return f"{about} {TEXT.repeats}" if several else about


def left_out(words: Words, n: int) -> str:
    """Which observations have no dot."""
    what, are = (words("{one}"), "is") if n == 1 else (words("{many}"), "are")
    return words(
        TEXT.answers["left out"], n=f"{n:,}", what=what, are=are, reason="a value is missing"
    )


def neighbours(words: Words, share: float, chance: float, several: bool) -> str:
    """The share of the closest neighbours of its own condition, and what chance gives (``several``
    repeats: their median)."""
    median = TEXT.answers["median"] if several else ""
    shares = {"share": percent(share), "chance": percent(chance)}
    return words(TEXT.answers["neighbours"], median=median, **shares)


def similar(words: Words, alike: Any) -> str:
    """The closest and the furthest pair in one repeat, and how many pairs differ (``alike``:
    ``_similarity.ConditionsAlike``)."""
    found = alike.found
    if found is None and alike.conditions < MIN_CONDITIONS:
        return ""
    if not alike.matched:
        return TEXT.answers["unshared"]
    pairs = [] if found is None else found.pairs()
    if not pairs:
        return words(TEXT.answers["few fields"])
    named = [" and ".join(str(found.conditions[i]) for i in pair) for pair in (pairs[0], pairs[-1])]
    far = [f"{found.distance[pair]:.2f}" for pair in (pairs[0], pairs[-1])]
    where = TEXT.answers["where"] if found.through.any() else ""
    said = words(
        TEXT.answers["distances"],
        where=where,
        close=named[0],
        near=far[0],
        far=named[1],
        most=far[1],
    )
    n, tested = found.reproducible()
    if not tested:
        return f"{said} {TEXT.answers['no pairs']}"
    of = f"the {count(tested, 'pair')}"
    return f"{said} {words(TEXT.answers['pairs'], n=n, of=of, are='is' if n == 1 else 'are')}"
