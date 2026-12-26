"""The ``[stopping]`` settings: the rules that decide when to stop, and the rules only shown.

::

    [stopping]
    rules = [{rule = "FixedFOVStrategy", target_fovs = 8}]
    watched = [{rule = "ScalarPrecisionStrategy", target_cv = 0.1, resampling_unit = "fov", \
sd_estimate = "upper_95"}]

    planned_repeats = 3
    min_fovs = 5

(each list on one line). ``rule`` is the class name of a packaged rule (``morphocoverage.
strategies``) and the other names are that class's own settings. A rule read on one feature
takes the readout when ``feature`` is left out; ``transform = "none"`` takes several features
as they are (another transform is ``{type = "...", settings = {...}}``, as a sampling plan
writes it). Without ``rules`` the default rules decide.

``planned_repeats`` is the number of biological repeats you plan for each condition: a live
session says "stop" only once it has seen them all (owner, 25 December 2026).

``min_fovs`` is the smallest number of fields of a group with which a rule of a live session may
say "enough" (owner, 26 December 2026; default ``MIN_FOVS``). A number of fields you chose
yourself (``FixedFOVStrategy``) is kept as given.

**A rule that counts cells may not decide** (owner, 24 December 2026): the microscope samples
fields, so in ``rules`` it is refused and in ``watched`` it is shown
(``results._counts_observations`` says which rules these are). The one exception is the default
pair: the mean-precision rule per cell beside the same rule per field, since a stop then needs
the fields to agree. A live session refuses the same rules, from Python and from a plan
(``counting_problem``); a replay and ``benchmark`` take every rule, to compare them.

Shared-private: used by ``settings`` and, through it, by the entry; ``counting_problem`` by
``workflows._live_order``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass, replace
from typing import Any

from ._brick_settings import SettingsError
from ._checks import is_integer
from ._packaged_rules import RULES, loaded
from ._style import rule_label
from ._wording import count, listing
from .results import _counts_observations
from .strategies import ScalarPrecisionStrategy
from .strategies.base import SamplingStrategy

STOPPING = "stopping"
DECIDE, WATCHED = "rules", "watched"
PLANNED = "planned_repeats"
LEAST = "min_fovs"
MIN_FOVS = 5  # the default of ``min_fovs``
RULE = "rule"
NO_TRANSFORM = "none"  # a rule on several features that takes them as they are: TOML has no null


def check_planned_repeats(planned: object) -> None:
    """Refuse (``ValueError``) a ``planned_repeats`` that is not a whole number from 1 on;
    ``None``: not stated."""
    if planned is not None and not (is_integer(planned) and planned >= 1):
        raise ValueError(
            f"{PLANNED} must be the number of biological repeats you plan, not {planned!r}"
        )


def planned_repeats(section: Mapping[str, Any]) -> int | None:
    """The planned repeats of the values of ``[stopping]`` (``None``: not stated)."""
    planned = section.get(PLANNED)
    try:
        check_planned_repeats(planned)
    except ValueError as error:
        raise SettingsError(f"[{STOPPING}] {error}") from error
    return planned


def check_min_fovs(least: object) -> None:
    """Refuse (``ValueError``) a ``min_fovs`` that is not a whole number from 1 on."""
    if not (is_integer(least) and least >= 1):
        raise ValueError(
            f"{LEAST} must be the smallest number of fields before a rule may say enough, a "
            f"whole number from 1 on, not {least!r}"
        )


def min_fovs(section: Mapping[str, Any]) -> int:
    """The ``min_fovs`` of the values of ``[stopping]`` (default ``MIN_FOVS``)."""
    least = section.get(LEAST, MIN_FOVS)
    try:
        check_min_fovs(least)
    except ValueError as error:
        raise SettingsError(f"[{STOPPING}] {error}") from error
    return least


def min_fovs_words(least: int) -> str:
    """``5 fields (the default)``, or ``3 fields (your setting; the default is 5)``."""
    whose = "the default" if least == MIN_FOVS else f"your setting; the default is {MIN_FOVS}"
    return f"{count(least, 'field')} ({whose})"


def _paired_with_fields(rule: SamplingStrategy, rules: Sequence[SamplingStrategy]) -> bool:
    """Whether ``rule`` is the per-cell half of the default pair, its per-field half in
    ``rules`` with the same limits."""
    if not isinstance(rule, ScalarPrecisionStrategy):
        return False
    per_field = replace(rule, resampling_unit="fov").config_id
    return any(other.config_id == per_field for other in rules)


def counting_problem(rules: Sequence[SamplingStrategy]) -> str | None:
    """Why ``rules`` may not decide when to stop: the first of them that counts cells, the
    default pair apart; ``None`` when they may."""
    for rule in rules:
        if _counts_observations(rule.configuration) and not _paired_with_fields(rule, rules):
            return (
                f"{rule_label(rule)!r} counts cells, so it may not decide when to stop: "
                "the microscope samples fields"
            )
    return None


def _entries(value: object, where: str) -> list[Mapping[str, Any]]:
    """The tables of one list, each with its ``rule``."""
    if not isinstance(value, list | tuple) or any(not isinstance(e, Mapping) for e in value):
        raise SettingsError(
            f'{where} must be a list of rules, such as [{{rule = "FixedFOVStrategy"'
            ", target_fovs = 8}]"
        )
    return list(value)


def _built(entry: Mapping[str, Any], where: str, readout: str | None) -> SamplingStrategy:
    """One rule of the settings; refused (``SettingsError``) with what is wrong in it."""
    name = entry.get(RULE)
    if not isinstance(name, str) or name not in RULES:
        known = listing(sorted(RULES), len(RULES))
        raise SettingsError(f"{where}: {RULE} = {name!r} is not a packaged rule: {known}")
    kind = RULES[name]
    given = {key: value for key, value in entry.items() if key != RULE}
    own = [f for f in fields(kind) if f.init and f.name != "name"] if is_dataclass(kind) else []
    known = [f.name for f in own]
    unknown = sorted(set(given) - set(known))
    if unknown:
        takes = f"it takes {listing(known, len(known))}" if known else "it takes none"
        raise SettingsError(f"{where}: {name} has no setting {unknown[0]!r}; {takes}")
    if "feature" in known and "feature" not in given:
        if readout is None:
            raise SettingsError(f"{where}: {name} needs a feature: give feature or a readout")
        given["feature"] = readout
    missing = [f.name for f in own if f.default is MISSING and f.name not in given]
    if missing:
        raise SettingsError(f"{where}: {name} also needs {listing(missing, len(missing))}")
    if given.get("transform") == NO_TRANSFORM:
        given["transform"] = None
    try:
        return kind(**{key: loaded(value) for key, value in given.items()})
    except (TypeError, ValueError, KeyError) as error:
        raise SettingsError(f"{where}: {name}: {error}") from error


def stopping_rules(
    section: Mapping[str, Any], readout: str | None
) -> tuple[tuple[SamplingStrategy, ...] | None, tuple[SamplingStrategy, ...]]:
    """The rules that decide (``None``: the default ones) and the rules only shown, from the
    values of ``[stopping]``; ``SettingsError`` for what cannot be used, a rule that counts
    cells among those that decide included."""
    found: dict[str, tuple[SamplingStrategy, ...]] = {}
    for key in (DECIDE, WATCHED):
        where = f"[{STOPPING}] {key}"
        found[key] = tuple(
            _built(entry, f"{where}, rule {number}", readout)
            for number, entry in enumerate(_entries(section.get(key, []), where), 1)
        )
    decide, watched = found[DECIDE], found[WATCHED]
    if DECIDE in section and not decide:
        raise SettingsError(f"[{STOPPING}] {DECIDE} is empty: name a rule, or remove the line")
    problem = counting_problem(decide)
    if problem is not None:
        raise SettingsError(
            f"[{STOPPING}] {DECIDE}: {problem}. Put it under {WATCHED}: it is then shown and "
            "recorded"
        )
    _refuse_repeated(decide, watched)
    return (decide or None), watched


def _refuse_repeated(
    decide: Sequence[SamplingStrategy], watched: Sequence[SamplingStrategy]
) -> None:
    """Refuse (``SettingsError``) a rule named twice with the same settings, in one list or
    in both."""
    seen: set[str] = set()
    for rule in (*decide, *watched):
        if rule.config_id in seen:
            raise SettingsError(f"[{STOPPING}] names the rule {rule_label(rule)!r} twice")
        seen.add(rule.config_id)


__all__ = [
    "MIN_FOVS",
    "RULE",
    "STOPPING",
    "check_min_fovs",
    "check_planned_repeats",
    "counting_problem",
    "min_fovs",
    "min_fovs_words",
    "planned_repeats",
    "stopping_rules",
]
