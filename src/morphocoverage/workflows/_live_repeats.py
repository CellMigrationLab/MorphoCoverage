"""The biological repeats of a live session: which one a field is of, how many are planned, and
whether the fields of a whole repeat are enough (private).

The rules decide for one group at a time, usually one well of one repeat. An experiment has
several repeats, so the word "stop" is kept for the moment when every planned repeat was seen
and each of its wells says enough (owner, 25 December 2026); before it a group is "enough". No
decision of a rule changes here.

**Per well and per repeat.** The rules that decide also read the fields of all wells of the
repeat together. This is shown beside the answer of the well and never decides.

**Repeats pooled in one group** (``group_cols`` leaves out ``biological_repeat``) are counted
from the fields' metadata, and every stop says so.

Shared-private: ``Repeats`` is used by ``workflows._live_order``; ``RepeatState`` and its words
by the text, the record and the watch of a live session.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .._style import SINGLE_LEVEL, group_label
from .._wording import count, listing
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..objectives import ObjectiveConfig
from ..online import _GroupSession
from ..results import Decision, StrategyResult, _target_decisions
from ..strategies.base import SamplingStrategy
from ._live_minimum import held
from ._watched_rules import WatchedRules


@dataclass(frozen=True)
class RepeatState:
    """The biological repeats of one condition at one field.

    ``repeat`` is the field's own (``None``: not named) and ``number`` its place among the
    ``seen``, from 1; ``planned`` is what the user stated, or ``None``. ``missing`` names the
    condition's groups whose last answer is not enough. ``pooled``: the field's group does not
    keep its repeats apart. ``results`` are the rules on every field of the repeat, its ``wells``
    together (0: the group is the whole repeat).
    """

    repeat: Any = None
    number: int = 0
    seen: int = 0
    planned: int | None = None
    missing: tuple[Mapping[str, Any], ...] = ()
    pooled: bool = False
    results: tuple[StrategyResult, ...] = ()
    wells: int = 0

    @property
    def complete(self) -> bool:
        """Whether an overall stop may be called one: every planned repeat was seen and each
        group of the condition says enough, or the fields name no repeat."""
        if self.planned is None:
            return not self.seen
        return self.seen >= self.planned and not self.missing


class Repeats:
    """The repeats of one session, field by field."""

    def __init__(
        self,
        rules: Sequence[SamplingStrategy],
        objective: ObjectiveConfig,
        planned: int | None,
        least: int,
    ) -> None:
        self.planned = planned
        self._least = least  # the fields before a rule may say enough
        self._rules = WatchedRules(rules, objective)
        self._seen: dict[Any, list[Any]] = {}  # each condition's repeats, in order
        self._answers: dict[Any, dict[tuple, tuple[dict[str, Any], bool]]] = {}
        self._together: dict[tuple, _GroupSession] = {}

    @property
    def awaited(self) -> bool:
        """Whether a condition seen so far still lacks a planned repeat."""
        planned = self.planned
        return planned is not None and any(len(seen) < planned for seen in self._seen.values())

    def add(
        self,
        added: _GroupSession,
        results: Sequence[StrategyResult],
        metadata: Mapping[str, Any],
    ) -> RepeatState:
        """The state after the newest field of the group ``added``, whose rules gave
        ``results`` and whose own ``metadata`` names what the group leaves out."""
        group = dict(results[0].group)
        condition = group.get(CONDITION_COLUMN, metadata.get(CONDITION_COLUMN))
        repeat = group.get(REPEAT_COLUMN, metadata.get(REPEAT_COLUMN))
        answers = self._answers.setdefault(condition, {})
        answers[tuple(group.values())] = (group, enough(results))
        missing = tuple(other for other, said in answers.values() if not said)
        if repeat is None:
            return RepeatState(planned=self.planned, missing=missing)
        seen = self._seen.setdefault(condition, [])
        if repeat not in seen:
            seen.append(repeat)
        state = RepeatState(repeat, seen.index(repeat) + 1, len(seen), self.planned, missing)
        if REPEAT_COLUMN not in group:
            return replace(state, pooled=True)
        wells = _well_columns(group)
        if not wells:
            return state
        of_repeat = sum(other[REPEAT_COLUMN] == repeat for other, _ in answers.values())
        return replace(state, results=self._whole(added, results, wells), wells=of_repeat)

    def _whole(
        self, added: _GroupSession, results: Sequence[StrategyResult], wells: Sequence[str]
    ) -> tuple[StrategyResult, ...]:
        """The rules on the fields of every well of the newest field's repeat together."""
        whole = {k: v for k, v in results[0].group.items() if k not in wells}
        key = tuple(whole.values())
        if key in self._together:
            self._together[key].append(added.newest)
        else:
            self._together[key] = _GroupSession(added.newest, [])
        together = self._together[key]
        if len(together.parts) == len(added.parts):  # one well so far: the same fields
            return tuple(results)
        observations = sum(len(part.objects) for part in together.parts)
        beside = replace(
            results[0], group=whole, n_fovs=len(together.parts), n_observations=observations
        )
        return tuple(held(self._rules.judge(together, beside), self._least))


def enough(results: Sequence[StrategyResult]) -> bool:
    """Whether the overall decision of one group's results is stop."""
    return bool(results) and _target_decisions(results)[-1].decision is Decision.STOP


def _well_columns(group: Mapping[str, Any]) -> list[str]:
    """The group's levels below the repeat, a well or a dish (``"single"``: there is none)."""
    return [
        column
        for column, value in group.items()
        if column not in (CONDITION_COLUMN, REPEAT_COLUMN) and value != SINGLE_LEVEL
    ]


def verdict_words(state: RepeatState | None) -> str:
    """What an overall stop is called: ``enough in this well, repeat 1 of 3``; ``stop, repeat
    3 of 3`` once every planned repeat was seen and is enough; ``stop`` without any repeat."""
    if state is None or not state.seen:
        return "stop"
    place = _place(state)
    if state.complete:
        return f"stop, {place}"
    here = "in this well" if state.wells else "here"
    waits = ""
    if state.planned is not None and state.seen >= state.planned:
        waits = f" (not yet: {listing([group_label(g) for g in state.missing], 4)})"
    return f"enough {here}, {place}{waits}"


def _place(state: RepeatState) -> str:
    """``repeat 1 of 3``, or how many repeats were seen when the group pools them."""
    if state.pooled:
        of = "" if state.planned is None else f" of {state.planned} planned"
        return f"{count(state.seen, 'repeat')} seen{of}"
    if state.planned is None:
        return f"repeat {state.number} (planned repeats not stated)"
    if state.number > state.planned:
        return f"repeat {state.number}, {state.planned} planned"
    return f"repeat {state.number} of {state.planned}"


def pooled_words(state: RepeatState | None) -> str:
    """The warning beside a stop on fields whose repeats are not kept apart, or ``""``."""
    if state is None or not state.pooled:
        return ""
    return (
        f"the fields of {count(state.seen, 'biological repeat')} are judged as one group: "
        f"group_cols leaves out {REPEAT_COLUMN}, so this says nothing about each repeat. Add "
        "it to group_cols"
    )


__all__ = ["RepeatState", "Repeats", "enough", "pooled_words", "verdict_words"]
