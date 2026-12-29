"""How the exploratory test counts repeats that hold different numbers of observations, and the
warning when one holds very few (private; words only: ``sampling_unit.contrast_cells`` decides).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from ._wording import listing

# The most repeats a sentence names before it counts the others.
NAMED = 4
# How the exploratory test counts, whatever the result (``contrast_cells.trusted_test``).
HOW_COUNTED = (
    "The values are divided by the mean of {control} in the same repeat when possible. When the "
    "repeats hold different numbers of {many}, the same number is taken from each. When a repeat "
    "has very few, all {many} are used and a warning says so."
)
# How the repeats weigh in a test on every observation, and in the test inside the fields.
LARGEST_COUNT, ALIKE = "the largest repeats count most", "every repeat counts the same"


class FewRepeat(NamedTuple):
    """A repeat with only ``n`` observations of ``who`` (a condition or its control)."""

    who: Any
    repeat: Any
    n: int

    def __str__(self) -> str:
        return f"repeat {self.repeat} of {self.who} has only {self.n}"


class FewRepeats(tuple[FewRepeat, ...]):
    """The sparse repeats of one test; a CSV file holds them in words."""

    def __str__(self) -> str:
        return "; ".join(map(str, self))


def few_named(who: tuple[Any, Any], few: tuple[Mapping[Any, int], Mapping[Any, int]]) -> FewRepeats:
    """The sparse repeats of a condition and its control (``who``; ``contrast_cells._balance``'s
    ``few``); empty without."""
    return FewRepeats(
        FewRepeat(name, repeat, n)
        for name, sizes in zip(who, few, strict=True)
        for repeat, n in sizes.items()
    )


def sparse(named: Iterable[Any]) -> list[str]:
    """Each sparse repeat of some tests once, in words (``named``: ``few_named`` of each)."""
    found = [str(few) for held in named if isinstance(held, FewRepeats) for few in held]
    return list(dict.fromkeys(found))


def unequal_words(named: Iterable[Any], many: str, weigh: str = LARGEST_COUNT) -> str:
    """The warning beside a result that uses repeats with very few observations (``named``:
    ``few_named`` of each test; ``many``: the observations), and what can be done; empty
    without."""
    found = sparse(named)
    if not found:
        return ""
    these = "this repeat" if len(found) == 1 else "these repeats"
    return (
        f"Very unequal numbers of {many}: {listing(found, NAMED)}. All {many} are used, so "
        f"{weigh}. You can image more fields of {these}, or compare the repeats in the figure."
    )
