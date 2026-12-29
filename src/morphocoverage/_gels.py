"""Whether a condition and its control lie on the same gel: the one rule on the column ``gel`` of
a table of blots (private; owner, 29 December 2026).

Two gels differ in exposure and transfer. When no gel of a repeat holds both the condition and its
control, their ratio can come from the gel. In every repeat: a difference is not called
reproducible. In some repeats only: they are named and nothing else changes. The values, the
changes and the p stay as they are. The gels are compared within a biological repeat, so gel "1" of
two repeats is two gels. An empty cell names no gel. A table of cells or fields is never read for
its gels: there the word can mean something else.

Every section reads the rule from the settings of the comparisons (``GELS``): the verdicts
(``repeats_verdict``, ``without_reproducible``) and the answers (``result_rules.compared``). The
data check names the repeats.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ._control import control_mask
from ._data_problems import Collector, _names
from ._observation_units import normalize_observation_unit, unit_words
from ._single_values import GEL_COLUMN, names_in, reads_gels
from ._statistics_roles import (
    EVIDENCE_COLUMN,
    EVIDENCE_NOTE_COLUMN,
    EXPLORATORY_SCREEN,
    NOT_REPRODUCIBLE,
)
from ._wording import listing
from .metadata import CONDITION_COLUMN, REPEAT_COLUMN

# The setting of a comparison: ``{condition: Apart}``, or ``None`` for blots without the column.
GELS = "gels"
# The mark of a pair of conditions without a shared gel under a figure, what it means, and the
# column of the figure's table that says so (never in its CSV file).
APART_MARK = "‡"
APART_WHY = "no gel holds both conditions, so the difference can come from the gel"
APART_COLUMN = "gels_apart"
APART_NOTE = "test across repeats not read: no shared gel"
_BLOTS = frozenset(("blot", "western_blot", "band", "lane", "gel"))


class Apart(NamedTuple):
    """The ``repeats`` whose gels never hold both a condition and its control, of the ``held``
    repeats with both."""

    repeats: list[Any]
    held: int

    @property
    def never(self) -> bool:
        """Whether no repeat has a gel with both."""
        return len(self.repeats) == self.held


def apart(
    objects: pd.DataFrame,
    unit: Any,
    control: Mapping[str, Any] | None,
    own: Mapping[Any, tuple[Any, Any]] | None = None,
    repeat_col: str | None = REPEAT_COLUMN,
) -> dict[Any, Apart]:
    """The comparisons with a repeat in which no gel holds both sides: each condition with the
    ``control``, or each of ``own`` (its name: the condition and its control). Without a
    ``repeat_col`` (different donors) the whole table is read as one repeat."""
    needed = {CONDITION_COLUMN, *(control or {} if own is None else ())}
    if not reads_gels(objects, unit) or not needed <= set(objects.columns):
        return {}
    conditions = objects[CONDITION_COLUMN]
    if own is None:
        reference = control_mask(objects, control or {})
        names = conditions[~reference].dropna().unique()
        sides = {name: (~reference & conditions.eq(name), reference) for name in names}
    else:
        sides = {name: (conditions.eq(c), conditions.eq(r)) for name, (c, r) in own.items()}
    repeats = pd.Series("", objects.index) if repeat_col is None else objects[repeat_col]
    found = {}
    for name, (treated, reference) in sides.items():
        both = [r for r in repeats[treated].unique() if r in set(repeats[reference])]
        gels = [
            tuple(names_in(objects.loc[side & repeats.eq(r), GEL_COLUMN]) for side in sides[name])
            for r in both
        ]
        lacking = [r for r, (mine, other) in zip(both, gels, strict=True) if not mine & other]
        if lacking:
            found[name] = Apart(lacking, len(both))
    return found


def gel_settings(objects: pd.DataFrame, unit: Any, *compared: Any) -> dict[str, Any]:
    """The setting ``GELS`` of a comparison (``compared``: as ``apart`` takes them); none for a
    table that is not of blots."""
    if reads_gels(objects, unit):
        return {GELS: apart(objects, unit, *compared)}
    blots = isinstance(unit, str) and normalize_observation_unit(unit).removesuffix("s") in _BLOTS
    return {GELS: None} if blots else {}


def _lacking(settings: Mapping[str, Any] | None) -> dict[Any, Apart]:
    """What ``apart`` found, from the ``settings`` of a comparison."""
    return (settings or {}).get(GELS) or {}


def apart_in(settings: Mapping[str, Any] | None) -> dict[Any, Apart]:
    """The comparisons of ``settings`` without a shared gel in any repeat."""
    return {name: one for name, one in _lacking(settings).items() if one.never}


def partly_apart(settings: Mapping[str, Any] | None) -> dict[Any, list[Any]]:
    """The repeats without a shared gel of the comparisons of ``settings`` that have one in
    another repeat."""
    return {name: one.repeats for name, one in _lacking(settings).items() if not one.never}


def with_apart(
    pairs: pd.DataFrame, objects: pd.DataFrame, unit: Any, repeat_col: str | None
) -> pd.DataFrame:
    """The ``pairs`` of conditions of a figure (``first``, ``second``), with ``APART_COLUMN`` when
    some pair has no shared gel in any repeat (the other arguments as ``apart`` takes them)."""
    own = {pair: pair for pair in zip(pairs["first"], pairs["second"], strict=True)}
    found = apart_in({GELS: apart(objects, unit, None, own, repeat_col)})
    return pairs.assign(**{APART_COLUMN: [pair in found for pair in own]}) if found else pairs


def lanes_assumed(settings: Mapping[str, Any] | None) -> bool:
    """Whether the ``settings`` are of blots whose gels are not known."""
    return (settings or {}).get(GELS, {}) is None


def without_reproducible(tests: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """The ``tests`` of a discovery with no comparison of ``apart_in`` called reproducible, and
    its note saying why."""
    held = tests["condition"].isin(list(apart_in(settings))) & tests["confirmed"].astype(bool)
    if not held.any():
        return tests
    tests = tests.assign(confirmed=tests["confirmed"].astype(bool) & ~held)
    level = np.where(tests["passes"].astype(bool), EXPLORATORY_SCREEN, NOT_REPRODUCIBLE)
    tests[EVIDENCE_COLUMN] = tests[EVIDENCE_COLUMN].mask(held, pd.Series(level, tests.index))
    tests[EVIDENCE_NOTE_COLUMN] = tests[EVIDENCE_NOTE_COLUMN].mask(held, APART_NOTE)
    return tests


def check_gels(c: Collector, objects: pd.DataFrame, unit: Any, *compared: Any) -> None:
    """What the data check says of the column ``gel``: that it is read, and a warning that names
    each condition and repeat without a shared gel."""
    if not reads_gels(objects, unit):
        return
    c.understood.append(
        f"{GEL_COLUMN!r} names the gel of each {unit_words(unit)[0]}: a difference is called "
        "reproducible only when a gel holds the condition and its control, in the same repeat."
    )
    found = apart(objects, unit, *compared)
    if not found:
        return
    named = [
        f"{name} in {'every repeat' if one.never else listing([str(r) for r in one.repeats], 6)}"
        for name, one in found.items()
    ]
    c.warning(
        f"No gel holds both the condition and its control: {'; '.join(named)}.",
        f"observation table, column {GEL_COLUMN!r}; conditions: {_names(list(found))}.",
        "The difference in these repeats can come from the gel. All values are used. Without a "
        "shared gel in any repeat, a difference is never called reproducible. Put the control on "
        "each gel.",
        code="no_shared_gel",
    )


__all__ = [
    "APART_COLUMN",
    "APART_MARK",
    "APART_NOTE",
    "APART_WHY",
    "GELS",
    "Apart",
    "apart",
    "apart_in",
    "check_gels",
    "gel_settings",
    "lanes_assumed",
    "partly_apart",
    "with_apart",
    "without_reproducible",
]
