"""The ``[stopping]`` settings: the rules that decide when to stop, and the rules only shown.

::

    [stopping]
    rules = [{rule = "FixedFOVStrategy", target_fovs = 8}]
    watched = [{rule = "ScalarPrecisionStrategy", target_cv = 0.1, resampling_unit = "fov", \
sd_estimate = "upper_95"}]

(each list on one line). ``rule`` is the class name of a packaged rule (``morphocoverage.
strategies``) and the other names are that class's own settings. A rule read on one feature
takes the readout when ``feature`` is left out; ``transform = "none"`` takes several features
as they are (another transform is ``{type = "...", settings = {...}}``, as a sampling plan
writes it). Without ``rules`` the default rules decide.

**A rule that counts cells may not decide** (owner, 24 December 2026): the microscope samples
fields, and the cells of one field are measured together, so in ``rules`` it is refused and in
``watched`` it is shown. ``counts_cells`` says which rules these are. The one exception is the
default pair: the mean-precision rule per cell beside the same rule per field, since a stop
then needs the fields to agree. ``Setup(rules=...)`` in Python takes every rule, to compare
them.

Shared-private: used by ``settings`` and, through it, by the entry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass, replace
from typing import Any

from ._brick_settings import SettingsError
from ._packaged_rules import RULES, loaded
from ._style import rule_label
from ._wording import listing
from .strategies import (
    FixedObjectStrategy,
    FixedObservationStrategy,
    PlannedObjectCountStrategy,
    ScalarPrecisionStrategy,
)
from .strategies.base import SamplingStrategy

STOPPING = "stopping"
DECIDE, WATCHED = "rules", "watched"
RULE = "rule"
NO_TRANSFORM = "none"  # a rule on several features that takes them as they are: TOML has no null
_PER_CELL = "object"  # the ``resampling_unit`` of a rule that draws or counts single cells
_COUNTS = (FixedObjectStrategy, FixedObservationStrategy, PlannedObjectCountStrategy)


def counts_cells(rule: SamplingStrategy) -> bool:
    """Whether ``rule`` counts or redraws single cells (or another observation) where the
    microscope samples fields: the fixed and the planned numbers of cells, and the
    mean-precision and descriptor-spread rules per cell."""
    return isinstance(rule, _COUNTS) or getattr(rule, "resampling_unit", None) == _PER_CELL


def _paired_with_fields(rule: SamplingStrategy, rules: Sequence[SamplingStrategy]) -> bool:
    """Whether ``rule`` is the per-cell half of the default pair, its per-field half in
    ``rules`` with the same limits."""
    if not isinstance(rule, ScalarPrecisionStrategy):
        return False
    per_field = replace(rule, resampling_unit="fov").config_id
    return any(other.config_id == per_field for other in rules)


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
    for rule in decide:
        if counts_cells(rule) and not _paired_with_fields(rule, decide):
            raise SettingsError(
                f"[{STOPPING}] {DECIDE}: {rule_label(rule)!r} counts cells, so it may not decide "
                "when to stop: the microscope samples fields, and the cells of one field are "
                f"measured together. Put it under {WATCHED}: it is then shown and recorded"
            )
    refuse_repeated(decide, watched)
    return (decide or None), watched


def refuse_repeated(
    decide: Sequence[SamplingStrategy], watched: Sequence[SamplingStrategy]
) -> None:
    """Refuse (``ValueError``) a rule given twice, with the same settings."""
    seen: set[str] = set()
    for rule in (*decide, *watched):
        if rule.config_id in seen:
            raise SettingsError(f"[{STOPPING}] names the rule {rule_label(rule)!r} twice")
        seen.add(rule.config_id)


__all__ = ["RULE", "STOPPING", "counts_cells", "refuse_repeated", "stopping_rules"]
