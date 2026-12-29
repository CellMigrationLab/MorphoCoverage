"""How the exploratory test counts repeats that hold different numbers of observations, and the
warning when one holds very few (private; words only: ``sampling_unit.contrast_cells`` decides).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ._wording import listing

# The most repeats a sentence names before it counts the others.
NAMED = 4
HAS_ONLY = "repeat {repeat} of {who} has only {n}"
# How the exploratory test counts, whatever the result (``contrast_cells.trusted_test``).
HOW_COUNTED = (
    "The values are divided by the mean of {control} in the same repeat when possible. When the "
    "repeats hold different numbers of {many}, the same number is taken from each. When a repeat "
    "has very few, all {many} are used and a warning says so."
)
# How the repeats weigh in a test on every observation, and in the test inside the fields.
LARGEST_COUNT, ALIKE = "the largest repeats count most", "every repeat counts the same"


def few_named(who: tuple[Any, Any], few: tuple[Mapping[Any, int], Mapping[Any, int]]) -> str:
    """The sparse repeats of a condition and its control (``who``; ``contrast_cells._balance``'s
    ``few``), in words: ``repeat 3 of siRNA 2 has only 4``; empty without."""
    return "; ".join(
        HAS_ONLY.format(repeat=repeat, who=name, n=n)
        for name, sizes in zip(who, few, strict=True)
        for repeat, n in sizes.items()
    )


def unequal_words(named: Iterable[Any], many: str, weigh: str = LARGEST_COUNT) -> str:
    """The warning beside a result that uses repeats with very few observations (``named``:
    ``few_named`` of each test; ``many``: the observations), and what can be done; empty
    without."""
    found = [part for text in named if isinstance(text, str) for part in text.split("; ") if part]
    found = list(dict.fromkeys(found))
    if not found:
        return ""
    these = "this repeat" if len(found) == 1 else "these repeats"
    return (
        f"Very unequal numbers of {many}: {listing(found, NAMED)}. All {many} are used, so "
        f"{weigh}. You can image more fields of {these}, or compare the repeats in the figure."
    )
