"""The repeats that rest on very few observations, and what their averages count in (private;
``cells_text``, ``repeat_plan_text``, ``workflows._html_plan``; owner, 2026-12-22, #787:
"count it and warn").

A biological repeat holding far fewer observations than the others (``contrast_cells.sparse``,
the rule that names it for the balanced test) still counts: its average weighs as much as the
other repeats' in the test across repeats. These sentences say so where the conditions are
compared and in the plan. A condition whose every repeat is small is not named: a table with
one value per repeat (one per mouse, one per blot) is a design, not a gap. Words only: no
number is computed from them.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, NamedTuple

import pandas as pd

from .._control import comparison_pairs
from .._identity import IdentityKey, identity_key
from .._wording import column_word, count, listing
from ..schema import observation_words
from .contrast_cells import sparse
from .contrast_repeats import MIN_REPEATS

# The most repeats a sentence names before it counts the others.
_NAMED = 4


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


def few_observations(contrast: Any) -> list[FewObservations]:
    """The sparse repeats of ``contrast``'s conditions and controls, from its per-repeat table
    (a feature's light contrast has no cell-level table), those of a condition whose every
    repeat is sparse left out; empty without a repeat column."""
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
        few = []
        for name, column in ((who, "observations"), (control, "control_observations")):
            sizes = dict(zip(rows[repeat_col], rows[column].astype(int), strict=True))
            few += [
                FewObservations(
                    condition=identity_key(condition),
                    who=str(name),
                    repeat=str(repeat),
                    n=sizes[repeat],
                    repeats=len(sizes),
                    is_control=column == "control_observations",
                    has_interval=bool(interval[repeat]),
                )
                for repeat in sparse(sizes)
            ]
        if len({f.repeat for f in few}) < len(rows):
            found += few
    return found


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
    what of the plan the average counts in, and that a condition with such a repeat still
    counts among those the plan corrects over; empty without such a repeat. A condition whose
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
    treated = {f.condition: f.who for f in few if not f.is_control}
    families = plan["experiment"].map(plan["experiment"].value_counts())
    shared = [who for key, who in treated.items() if (families[(keys == key).to_numpy()] > 1).any()]
    also = (
        f" {listing(shared, _NAMED)} also {'counts' if len(shared) == 1 else 'count'} as "
        f"{'a condition' if len(shared) == 1 else 'conditions'} in the plan for the others."
        if shared
        else ""
    )
    return f"{_who_has(contrast, few)}, {counted}.{also}"


__all__ = ["few_in_plan", "few_in_test", "few_observations"]
