"""“What can this report not tell?”, “Where are my results?” and “About the input” (private;
``answers``)."""

from __future__ import annotations

from ...sampling_unit._text_bank import section
from .words import Words

TEXT = section("limits")


def lines(
    words: Words,
    *,
    same_wells: bool,
    order: bool,
    positions: bool,
    new_kinds: bool,
    features: bool,
    mapped: bool,
) -> list[str]:
    """What the report cannot tell: ``same_wells``: each condition is in the same wells in every
    repeat; ``order``, ``positions``: named; ``new_kinds``: checked; ``features``: named;
    ``mapped``: the page has the maps."""
    told = {
        "unmeasured": True,
        "staining": words.fields,
        "preparation": not words.fields,
        "position": same_wells,
        "order": words.fields and not order,
        "neighbours": words.fields and not positions,
        "new kinds": words.fields and not words.alone and features and not new_kinds,
        "overall": not mapped,
    }
    return [words(TEXT.answers[key]) for key, say in told.items() if say]
