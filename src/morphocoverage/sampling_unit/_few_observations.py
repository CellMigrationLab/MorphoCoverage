"""The repeats that rest on very few observations, and what their averages count in (private;
``cells_text``, ``repeat_plan_text``, ``workflows._html_plan``; owner, 2026-12-22, #787:
"count it and warn").

A biological repeat holding far fewer observations than the others (``contrast_cells.sparse``)
still counts: in the exploratory test every observation is used (``unequal_words``), and its
average weighs as much as the other repeats' in the test across repeats. These sentences say
so where the conditions are compared and in the plan. A condition whose every repeat is small
is not named: a table with one value per repeat (one per mouse, one per blot) is a design, not a
gap. Words only: no number is computed from them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any, NamedTuple

import pandas as pd

from .._control import comparison_pairs
from .._identity import IdentityKey, identity_key
from .._wording import column_word, count, listing
from ..schema import observation_words
from .contrast_cells import few_repeats
from .contrast_repeats import MIN_REPEATS

# The most repeats a sentence names before it counts the others.
_NAMED = 4
_HAS_ONLY = "repeat {repeat} of {who} has only {n}"


class FewObservations(NamedTuple):
    """One side of a contrast (``who``: the condition, or its control) with only ``n``
    observations in ``repeat``, one of ``repeats``; the contrast's ``condition``, and whether
    that repeat has an interval of d, without which the plan leaves it out of the variation."""

    condition: IdentityKey
    who: str
    repeat: str
    n: int
    repeats: int
    is_control: bool
    has_interval: bool

    @property
    def named(self) -> str:
        """The repeat as ``unequal_words`` names it."""
        return _HAS_ONLY.format(repeat=self.repeat, who=self.who, n=self.n)


def few_observations(contrast: Any) -> list[FewObservations]:
    """The sparse repeats of ``contrast``'s conditions and controls, from its per-repeat table
    (a feature's light contrast has no cell-level table), by the rule of the tests
    (``contrast_cells.few_repeats``); empty without a repeat column."""
    table = getattr(contrast, "table", pd.DataFrame())
    repeat_col = contrast.settings.get("repeat_col")
    if repeat_col is None or repeat_col not in table:
        return []
    named = comparison_pairs(contrast.settings.get("comparisons") or [])
    held = table[(table["observations"] > 0) & (table["control_observations"] > 0)]
    found = []
    for (condition, control), rows in held.groupby(["condition", "control_condition"], sort=False):
        interval = dict(zip(rows[repeat_col], rows["d_low"].notna(), strict=True))
        who = named[condition][0] if condition in named else condition
        names = {"observations": who, "control_observations": control}
        sizes = [
            dict(zip(rows[repeat_col], rows[column].astype(int), strict=True)) for column in names
        ]
        for (column, name), few in zip(names.items(), few_repeats(*sizes), strict=True):
            found += [
                FewObservations(
                    condition=identity_key(condition),
                    who=str(name),
                    repeat=str(repeat),
                    n=n,
                    repeats=len(rows),
                    is_control=column == "control_observations",
                    has_interval=bool(interval[repeat]),
                )
                for repeat, n in few.items()
            ]
    return found


def few_by_condition(contrast: Any) -> dict[IdentityKey, str]:
    """``few_named`` of each condition of ``contrast`` with such a repeat, by its key."""
    named: dict[IdentityKey, list[str]] = {}
    for few in few_observations(contrast):
        named.setdefault(few.condition, []).append(few.named)
    return {condition: "; ".join(said) for condition, said in named.items()}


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
        _HAS_ONLY.format(repeat=repeat, who=name, n=n)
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
        f"Very unequal numbers of {many}: {listing(found, _NAMED)}. All {many} are used, so "
        f"{weigh}. You can image more fields of {these}, or compare the repeats in the figure."
    )


def _who_has(contrast: Any, few: list[FewObservations]) -> str:
    """``siRNA 2 has 1 cell in biological repeat 3: its average there is uncertain``."""
    unit = observation_words(contrast.settings)[0]
    word = column_word(contrast.settings["repeat_col"])
    said = [f"{f.who} has {count(f.n, unit)} in {word} {f.repeat}" for f in few]
    said = list(dict.fromkeys(said))
    averages = "its average there is" if len(said) == 1 else "their averages there are"
    return f"{listing(said, _NAMED)}: {averages} uncertain"


def few_in_test(contrast: Any, conditions: Collection[IdentityKey]) -> str:
    """Where ``conditions`` are compared: the few observations of a repeat, and that its
    average counts in full; empty without such a repeat."""
    few = [f for f in few_observations(contrast) if f.condition in conditions]
    if not few:
        return ""
    tested = any(f.repeats >= MIN_REPEATS for f in few)
    where = "test across repeats" if tested else "change across repeats"
    return (
        f"{_who_has(contrast, few)}, but counted in full, like every other repeat, in the {where}."
    )


def few_in_plan(contrast: Any, conditions: Collection[IdentityKey] | None = None) -> str:
    """In the plan of the next experiment (of ``conditions``, every one by default): the same,
    and what of the plan the average counts in; empty without such a repeat. A condition whose
    plan shows no change is left out: its average counts in nothing shown."""
    plan = getattr(contrast, "plan", pd.DataFrame())
    if not len(plan):
        return ""
    keys = plan["condition"].map(identity_key)
    planned = set(keys[plan["change"].notna()])
    if conditions is not None:
        planned &= set(conditions)
    few = [f for f in few_observations(contrast) if f.condition in planned]
    if not few:
        return ""
    counted = "but counted in full, like every other repeat, in this plan"
    if not all(f.has_interval for f in few):
        # The plan takes its effect and its variation from the repeats with an interval.
        small = len({(f.who, f.repeat) for f in few}) == 1
        which = "this repeat" if small else "a repeat too small to give an interval"
        counted = (
            f"but counted in full in the change shown; {which} does not count in the number of "
            "repeats needed"
        )
    return f"{_who_has(contrast, few)}, {counted}."
