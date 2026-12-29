"""Sub-experiments: which biological repeats may be compared (private).

A screen often runs as several sub-experiments: each target's reagents imaged with their own
control in their own biological repeats. The conditions of one sub-experiment are linked by a
biological repeat they were both compared in (``experiments``; the whole report when every
condition shares the repeats); values of two sub-experiments share nothing and are not compared.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .._connected import connected_groups
from .._control import VS
from .._report_text import section
from .._seeds import group_key
from .._wording import listing

TEXT = section("tests").experiments


def experiments(repeats: Mapping[Any, Iterable[Any]]) -> dict[Any, int]:
    """Each condition's sub-experiment, numbered from 0 in the order of ``repeats``: the
    conditions linked by a shared biological repeat (``repeats`` maps a condition to the
    repeats it was compared with the control in)."""
    first: dict[Any, Any] = {}
    links = []
    for condition, held in repeats.items():
        for repeat in held:
            if repeat in first:
                links.append((condition, first[repeat]))
            else:
                first[repeat] = condition
    group = connected_groups(list(repeats), links)
    numbers: dict[Any, int] = {}
    return {c: numbers.setdefault(group[c], len(numbers)) for c in repeats}


def repeat_experiments(
    groups: Iterable[Mapping[str, Any]],
    control: set[Any],
    condition_col: str,
    repeat_col: str,
) -> dict[Any, int]:
    """Each biological repeat's sub-experiment, from the analysis ``groups`` (dicts of their
    column values) and the keys (``_seeds.group_key``) of the ``control`` groups: the repeats
    linked by a condition other than the control (``experiments``). A repeat holding only the
    control belongs to none and is left out, so it stays comparable with every repeat; empty
    without both columns or without a condition beside the control."""
    held: dict[Any, list[Any]] = {}
    for group in groups:
        if condition_col not in group or repeat_col not in group:
            return {}
        if group_key(dict(group)) not in control:
            held.setdefault(group[condition_col], []).append(group[repeat_col])
    family = experiments(held)
    numbers: dict[Any, int] = {}
    for condition, members in held.items():
        for repeat in members:
            numbers.setdefault(repeat, family[condition])
    return numbers


def not_compared(conditions: list[str], control: str, word: str = "biological repeat") -> str:
    """``Not tested across repeats: cond3 (no biological repeat holds both it and ctrl).``: the
    conditions imaged in no repeat beside the control, which no test of “Do the features differ
    between conditions?” across repeats can include. A comparison's label names its own reference
    (``THBS5_SiFBN2 vs THBS5_SiNC``), so it is said alone: ``(no biological repeat holds both)``
    (owner, 2026-10-05)."""
    names, one = listing(conditions, 4), len(conditions) == 1
    if conditions and all(VS in str(c) for c in conditions):
        why = f"no {word} holds both" if one else f"for each, no {word} holds both"
    elif one:
        why = f"no {word} holds both it and {control}"
    else:
        why = f"none shares a {word} with {control}"
    return f"Not tested across repeats: {names} ({why})."


def left_out(held: list[str], missing: list[str], control: str, word: str) -> str:
    """``3 of its 4 biological repeats hold ctrl; 2026_01_26 left out``: a condition imaged in
    repeats without the control (the wording of ``condition_contrast``'s reading)."""
    n = len(held)
    verb = "holds" if n == 1 else "hold"
    return f"{n} of its {n + len(missing)} {word}s {verb} {control}; {listing(missing, 3)} left out"


def control_only(repeats: list[str], control: str, word: str) -> str:
    """The repeats holding only the control, which no comparison pools (the wording of
    ``condition_contrast``'s balance paragraph): ``The ctrl of biological repeat R3, which
    holds no other condition, is in no comparison.``"""
    which = f"{word} {repeats[0]}" if len(repeats) == 1 else f"{word}s {listing(repeats, 3)}"
    holds = "holds" if len(repeats) == 1 else "hold"
    return TEXT["control only"].format(control=control, which=which, holds=holds)


def bridges(repeats: Mapping[Any, Iterable[Any]]) -> dict[Any, int]:
    """The conditions that join otherwise separate sets of repeats into one sub-experiment,
    each with the number of sets it joins: without it, the other conditions of its
    sub-experiment would fall into two or more (``repeats`` as for ``experiments``). The
    sub-experiments are as ``experiments`` defines them; this only says why one is whole."""
    family = experiments(repeats)
    found: dict[Any, int] = {}
    for condition in repeats:
        others = {
            c: list(held)
            for c, held in repeats.items()
            if c != condition and family[c] == family[condition]
        }
        parts = len(set(experiments(others).values())) if others else 0
        if parts > 1:
            found[condition] = parts
    return found


def same_experiment(blocks: Mapping[Any, int], first: Any, second: Any) -> bool:
    """Whether two repeats may be compared: the same sub-experiment, or either in none."""
    return first not in blocks or second not in blocks or blocks[first] == blocks[second]
