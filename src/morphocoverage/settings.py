"""Settings as one editable file: load, modify, run (MorphoBricks-Spec ADR 0011).

The same verbs as every MorphoBricks brick, through the vendored module
(``morphocoverage._brick_settings``, never edited) and the packaged ``defaults.toml``:
``default_settings`` and ``load_settings`` give the settings (the defaults, or a file or mapping
merged onto them), ``update_settings`` changes them, ``save_settings`` writes them whole (TOML,
or JSON by suffix) and ``request_parameters`` gives the flat values of one section overlaid on
``common``. A file may hold only what it changes; a setting off by default has no ``default`` in
``defaults.toml`` and is left out until a file sets it.

The sections (ADR 0011, migration row 7; ADR 0013 as amended on 16 December 2026):

- ``common``: the keys several bricks' entries share (``channel_ids``, ``device``,
  ``keep_border_objects``); MorphoCoverage takes none of them, so it is empty;
- ``entry``: the run of ``morphocoverage run INPUT`` (ADR 0007): ``object_set``, the guided
  session's answers (``workflows.guided.Answers``: ``aim``, ``features``, ``readout``,
  ``observation_unit``, the controls, ``design``, ...), ``n_jobs`` and, for a feature table,
  how to read it (``format``, ``fovs``, ``columns``, ``group_cols``, ``select``; Spec ADR 0007
  T2-T6, ``workflows.table_input``; refused for a feature output). The entry
  (``morphocoverage.workflows.entry``) checks them against its declaration and the input, and
  never fills in a ``defaults.toml`` default (ADR 0007 R2);
- ``objective`` and ``rare``: ``ObjectiveConfig`` and its ``RareTarget``
  (``objective_config``), for ``sufficiency_report``, ``run_strategies`` and the live session;
- ``calibration``: ``CalibrationSettings`` (``calibration_settings``), for
  ``sufficiency_report(..., calibration=...)``;
- ``stopping``: the stopping rules (``stopping_rules``): ``rules`` decide, ``watched`` are only
  shown by the live session. Off by default: the default rules then decide.

Until 0.3 the entry's keys were in ``[common]`` and ``[table]``: settings that still name one
there are refused, a line for each key with its new place (``morphocoverage.moved_settings``),
by ``load_settings``, ``update_settings`` and ``save_settings`` (which then writes nothing).

Every key of ``objective``, ``rare`` and ``calibration`` is off by default (no ``default`` in
``defaults.toml``): ``objective_config`` gives ``ObjectiveConfig``'s own default objective
(population) when ``[objective]`` is absent, and the entry then follows the objective the
declared targets make. The entry uses them as settings like ``entry``'s (owner decision of 2
December 2026): ``Setup``'s ``sampling_objective``, ``rare`` and ``calibration``.

The module checks the structure; ``objective_config`` and ``calibration_settings`` build the
configuration objects, which check every value (``load_settings`` and ``update_settings`` build
them too, so a value they refuse is refused when the file is read). Refusals are
``SettingsError`` (a ``ValueError``), naming the setting.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any

from . import _brick_settings as brick
from . import _stopping_settings as _stopping
from ._brick_settings import SettingsError
from .moved_settings import ENTRY, OLD_SETTINGS
from .objectives import ObjectiveConfig, RareTarget
from .strategies.base import SamplingStrategy
from .sufficiency import CalibrationSettings

DEFAULTS_FILE = "defaults.toml"
COMMON = brick.COMMON
OBJECTIVE, RARE, CALIBRATION = "objective", "rare", "calibration"
STOPPING = _stopping.STOPPING
SECTIONS = (COMMON, ENTRY, OBJECTIVE, RARE, CALIBRATION, STOPPING)
CALIBRATION_KEYS = ("fov_counts", "draws", "random_state")


@cache
def _declared() -> Mapping[str, Mapping[str, brick.Entry]]:
    """The packaged defaults file, ``{section: {key: Entry}}``, read once, read-only."""
    text = files("morphocoverage").joinpath(DEFAULTS_FILE).read_text(encoding="utf-8")
    sections = brick.read_defaults(tomllib.loads(text))
    return MappingProxyType({name: MappingProxyType(e) for name, e in sections.items()})


def declared() -> dict[str, dict[str, brick.Entry]]:
    """Every declared setting with its default, unit and help, ``{section: {key: Entry}}``."""
    return {section: dict(entries) for section, entries in _declared().items()}


def _refuse_moved(source: object) -> None:
    """Refuse settings that still name a key's place before Spec ADR 0013, a line for each key."""
    problems = OLD_SETTINGS.problems(source)
    if problems:
        raise SettingsError(OLD_SETTINGS.message(problems))


def _checked(settings: dict[str, Any]) -> dict[str, Any]:
    """``settings`` once the configuration objects accept their sections, or refused."""
    objective_config(settings)
    calibration_settings(settings)
    # Only whether the rules can be built: the readout may be named later.
    stopping_rules(settings, (settings.get(ENTRY) or {}).get("readout") or "readout")
    return settings


def default_settings(sections: list[str] | None = None) -> dict[str, Any]:
    """The settings at their defaults: ``common`` and ``sections`` (every section when None)."""
    return brick.default_settings(_declared(), sections)


def load_settings(
    source: str | os.PathLike | Mapping | None = None, sections: list[str] | None = None
) -> dict[str, Any]:
    """A settings file (TOML, or JSON by suffix) or mapping merged onto the defaults.

    None gives the defaults. A key in its place before Spec ADR 0013 is refused, naming its new
    place, and so is an unknown section or key and a value ``ObjectiveConfig``, ``RareTarget``
    or ``CalibrationSettings`` refuses (``SettingsError``).
    """
    _refuse_moved(source)
    if source is None:
        return default_settings(sections)
    return _checked(brick.load_settings(source, _declared(), sections))


def update_settings(settings: Mapping, changes: Mapping) -> dict[str, Any]:
    """``settings`` with ``changes`` (``{section: {key: value}}``) merged in, checked; the
    "modify" step: ``settings`` is left as it was, and nothing changes on a refusal."""
    _refuse_moved(changes)
    return _checked(brick.update_settings(settings, changes, _declared()))


def save_settings(settings: Mapping, path: str | os.PathLike) -> Path:
    """Write the whole ``settings`` to ``path`` (TOML, or JSON by suffix), checked; return it.

    TOML has no null: a setting set to None is refused for a ``.toml`` path (leave it out). A key
    in its place before Spec ADR 0013 is refused, naming its new place, and nothing is written.
    """
    _refuse_moved(settings)
    _checked(dict(settings))
    return brick.save_settings(settings, path)


def request_parameters(settings: Mapping, section: str | None = None) -> dict[str, Any]:
    """The flat values of one request: ``common`` overlaid with ``section``."""
    return brick.request_parameters(settings, section)


def _built(kind: type, values: Mapping[str, Any], section: str) -> Any:
    """``kind(**values)``, its refusal a ``SettingsError`` naming the section."""
    try:
        return kind(**values)
    except (TypeError, ValueError) as error:
        raise SettingsError(f"[{section}]: {error}") from error


def objective_config(settings: Mapping) -> ObjectiveConfig:
    """The ``ObjectiveConfig`` of ``settings``: ``[objective]`` (``ObjectiveConfig``'s default
    objective when absent), with the ``RareTarget`` of ``[rare]`` when that section sets any
    value."""
    objective = dict(settings.get(OBJECTIVE) or {})
    rare_values = dict(settings.get(RARE) or {})
    rare = _built(RareTarget, rare_values, RARE) if rare_values else None
    return _built(ObjectiveConfig, {**objective, "rare": rare}, OBJECTIVE)


def calibration_settings(settings: Mapping) -> CalibrationSettings | None:
    """The ``CalibrationSettings`` of ``[calibration]``, or None when it sets nothing; refused
    when it sets some of ``fov_counts``, ``draws`` and ``random_state`` but not all (none has
    a default: each is the user's choice)."""
    values = dict(settings.get(CALIBRATION) or {})
    if not values:
        return None
    missing = [key for key in CALIBRATION_KEYS if key not in values]
    if missing:
        raise SettingsError(f"[{CALIBRATION}] sets some values but not {missing}")
    counts = values["fov_counts"]
    if not isinstance(counts, list | tuple) or not counts:
        raise SettingsError(f"[{CALIBRATION}] fov_counts must be a non-empty list of FOV counts")
    return _built(CalibrationSettings, {**values, "fov_counts": tuple(counts)}, CALIBRATION)


def stopping_rules(
    settings: Mapping, readout: str | None = None
) -> tuple[tuple[SamplingStrategy, ...] | None, tuple[SamplingStrategy, ...]]:
    """The stopping rules of ``[stopping]``: those that decide (``None`` when it gives none:
    the default ones, as ``Setup(rules=None)``) and those only shown (``Setup.watched_rules``).

    A rule read on one feature takes ``readout`` (default: ``[entry] readout``) unless it
    names its own. A rule that counts cells is refused among those that decide
    (``_stopping_settings``)."""
    section = dict(settings.get(STOPPING) or {})
    if readout is None:
        readout = (settings.get(ENTRY) or {}).get("readout")
    return _stopping.stopping_rules(section, readout)


__all__ = [
    "CALIBRATION",
    "COMMON",
    "DEFAULTS_FILE",
    "ENTRY",
    "OBJECTIVE",
    "RARE",
    "SECTIONS",
    "STOPPING",
    "SettingsError",
    "calibration_settings",
    "declared",
    "default_settings",
    "load_settings",
    "objective_config",
    "request_parameters",
    "save_settings",
    "stopping_rules",
    "update_settings",
]
