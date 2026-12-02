"""The settings of the entry on a feature output (MorphoBricks-Spec ADR 0007 RE5, RE6, R2).

ADR 0007's choices are ADR 0011's settings: one settings file (TOML, ``[common]`` and the other
sections of ``defaults.toml``) is what a person passes to ``morphocoverage run`` and gets back in
the output (``settings_used.toml``). Written here with MorphoCoverage's own code, as
preprocessing's ``entry_settings`` does for the bricks that pin it:

- **The declaration**: ``defaults.toml`` (``default``, ``unit``, ``help``) plus the static
  ``entry_settings.json`` keyed ``<section>.<key>``: ``type``, ``allowed`` (a list, or
  ``{"from_export": <source>}``: ``object_sets``, ``feature_columns`` or ``observation_units``
  of the feature output), ``required`` (``"always"``, ``"never"`` or ``{"when": {"setting":
  <key>, "nonempty": true}}`` or ``{"when": {"setting": <key>, "in": [...]}}``),
  ``affects_values`` and, for a setting the entry does not use, ``outside_entry`` (why). The two
  key sets are equal (``declaration``); no ``default`` is declared, since none of the Spec's
  closed list applies to MorphoCoverage.
- **The values and their sources** (``resolve``): ``given`` (read with ADR 0011's
  ``set_values``, nothing added), ``record`` (an earlier output's), ``fixed`` (the one allowed
  value from the feature output) or ``execution_default`` (``n_jobs``, an execution setting,
  RE7). ``defaults.toml``'s defaults are never applied (R2). Every problem of a given value is one
  ``ENTRY_SETTING_INVALID``; every required setting nothing gives, one ``ENTRY_SETTING_MISSING``.
  A setting outside the entry (``[objective]``, ``[rare]``, ``[calibration]``) is accepted only
  at its default, recorded and not used; any other value is refused, never ignored.
- **The file to fill** (``template``): ``morphocoverage settings -o FILE --feature-output OUTPUT``:
  every value given or defaulted, a ``"<CHOOSE: ...>"`` placeholder with the allowed values for
  each setting that is always required, and each conditionally required one as a comment.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any

from .. import _brick_settings as brick
from ..settings import DEFAULTS_FILE
from ._entry_errors import (
    InvalidSetting,
    MissingSetting,
    entry_setting_invalid,
    entry_setting_missing,
)

DECLARATION_FILE = "entry_settings.json"
PLACEHOLDER = "<CHOOSE:"
GIVEN, RECORD, FIXED, EXECUTION_DEFAULT = "given", "record", "fixed", "execution_default"
EXPORT_SOURCES = ("object_sets", "feature_columns", "observation_units")
TYPES = ("string", "integer", "number", "boolean", "table", "list[string]", "list[integer]")
_FIELDS = {"type", "allowed", "required", "affects_values", "outside_entry"}
_FIX = "Give one of the allowed values."
Allowed = Callable[[str], tuple | None]


class DeclarationError(ValueError):
    """``defaults.toml`` and ``entry_settings.json`` do not make one declaration (row E5)."""


@dataclass(frozen=True)
class Declared:
    """One declared setting: ``key`` (``<section>.<key>``), its ``type``, static ``allowed``
    values or ``from_export`` source, ``required``, ``affects_values``, ``outside_entry`` (why
    the entry does not use it, or None), and ``defaults.toml``'s ``help`` and default."""

    key: str
    type: str
    allowed: tuple | None
    from_export: str | None
    required: Any
    affects_values: bool
    outside_entry: str | None
    help: str
    has_default: bool
    default: Any


def _declared(key: str, entry: Mapping[str, Any], default: brick.Entry) -> Declared:
    """One setting of the declaration, its fields checked."""
    extra = sorted(set(entry) - _FIELDS)
    allowed = entry.get("allowed")
    source = allowed.get("from_export") if isinstance(allowed, Mapping) else None
    problems = [
        f"unknown fields {extra}" * bool(extra),
        f"type {entry.get('type')!r}" * (entry.get("type") not in TYPES),
        f"source {source!r}" * (isinstance(allowed, Mapping) and source not in EXPORT_SOURCES),
        "affects_values" * (not isinstance(entry.get("affects_values"), bool)),
    ]
    if any(problems):
        raise DeclarationError(f"{key}: {'; '.join(p for p in problems if p)}")
    return Declared(
        key=key,
        type=entry["type"],
        allowed=tuple(allowed) if isinstance(allowed, list) else None,
        from_export=source,
        required=entry.get("required", "never"),
        affects_values=entry["affects_values"],
        outside_entry=entry.get("outside_entry"),
        help=default.help,
        has_default=default.has_default,
        default=default.default,
    )


@cache
def declaration() -> Mapping[str, Declared]:
    """MorphoCoverage's declaration, read once from its two package files (no computing
    module imported); ``DeclarationError`` when their key sets differ or a field is wrong."""
    package = files("morphocoverage")
    defaults = brick.read_defaults(
        tomllib.loads(package.joinpath(DEFAULTS_FILE).read_text(encoding="utf-8"))
    )
    declared = json.loads(package.joinpath(DECLARATION_FILE).read_text(encoding="utf-8"))
    keys = {f"{s}.{k}": e for s, entries in defaults.items() for k, e in entries.items()}
    if set(keys) != set(declared):
        differ = sorted(set(keys) ^ set(declared))
        raise DeclarationError(f"defaults.toml and {DECLARATION_FILE} differ: {differ}")
    return MappingProxyType({k: _declared(k, declared[k], keys[k]) for k in sorted(declared)})


@dataclass(frozen=True)
class EntrySettings:
    """The settings of one entry run: ``values`` (``<section>.<key>`` -> value) and where each
    came from (``sources``)."""

    values: Mapping[str, object]
    sources: Mapping[str, str]
    declared: Mapping[str, Declared] = field(repr=False, compare=False)

    def record(self) -> dict[str, dict[str, object]]:
        """The run record's ``settings``: every key's value, source and ``affects_values``;
        a given value equal to ``defaults.toml``'s default carries ``equals_default``."""
        found: dict[str, dict[str, object]] = {}
        for key in sorted(self.values):
            declared = self.declared[key]
            entry: dict[str, object] = {"value": self.values[key], "source": self.sources[key]}
            if self.sources[key] == GIVEN and declared.has_default:
                entry["equals_default"] = self.values[key] == declared.default
            entry["affects_values"] = declared.affects_values
            found[key] = entry
        return found

    def common(self, name: str, default: Any = None) -> Any:
        """The value of ``common.<name>``, or ``default`` when it has none."""
        return self.values.get(f"{brick.COMMON}.{name}", default)

    def as_settings(self) -> dict[str, dict[str, object]]:
        """The values as ADR 0011 settings, ``{section: {key: value}}``."""
        sections: dict[str, dict[str, object]] = {}
        for key, value in sorted(self.values.items()):
            section, name = key.split(".", 1)
            sections.setdefault(section, {})[name] = value
        return sections


def given_values(source: str | os.PathLike | Mapping | None) -> tuple[dict, list[InvalidSetting]]:
    """The values a settings file or mapping sets (``<section>.<key>`` -> value), read with
    ADR 0011's ``set_values`` (no default added), and the structure problem, if any."""
    if source is None:
        return {}, []
    package = files("morphocoverage").joinpath(DEFAULTS_FILE).read_text(encoding="utf-8")
    try:
        found = brick.set_values(source, brick.read_defaults(tomllib.loads(package)))
    except brick.SettingsError as error:  # fallback: one ENTRY_SETTING_INVALID item
        return {}, [InvalidSetting("settings", str(error), "Correct the settings file.")]
    return {f"{s}.{k}": v for s, entries in found.items() for k, v in entries.items()}, []


def _scalar(item: object, kind: str) -> bool:
    """Whether ``item`` is of the scalar type ``kind``."""
    if kind == "string":
        return isinstance(item, str)
    if kind == "boolean":
        return isinstance(item, bool)
    if kind == "integer":
        return isinstance(item, int) and not isinstance(item, bool)
    return isinstance(item, int | float) and not isinstance(item, bool)


def _type_ok(declared: Declared, value: object) -> bool:
    """Whether ``value`` is of the declared type."""
    if declared.type == "table":
        return isinstance(value, Mapping)
    if declared.type.startswith("list["):
        return isinstance(value, list) and all(_scalar(v, declared.type[5:-1]) for v in value)
    return _scalar(value, declared.type)


def allowed_values(declared: Declared, allowed_of: Allowed) -> tuple | None:
    """The setting's allowed values (static, or from the feature output), None for any."""
    if declared.allowed is not None:
        return declared.allowed
    return None if declared.from_export is None else allowed_of(declared.from_export)


def _problem(declared: Declared, value: object, allowed: tuple | None) -> InvalidSetting | None:
    """Why a given value is refused, or None."""
    key = declared.key
    if isinstance(value, str) and value.startswith(PLACEHOLDER):
        reason = "still a placeholder; it is not required here"
        return InvalidSetting(key, reason, "Choose a value or remove the line.")
    if declared.outside_entry is not None and (
        not declared.has_default or value != declared.default
    ):
        reason = f"not used by the entry ({declared.outside_entry})"
        return InvalidSetting(key, reason, "Remove it from the settings given to the entry.")
    if not _type_ok(declared, value):
        return InvalidSetting(key, f"{value!r} is not of type {declared.type}", _FIX)
    items = value if isinstance(value, list) else [value]
    outside = [] if allowed is None else [v for v in items if v not in allowed]
    if outside:
        shown = " | ".join(str(v) for v in allowed)
        return InvalidSetting(key, f"{outside[0]!r} is not one of {shown}", _FIX)
    return None


def required(declared: Declared, values: Mapping[str, object]) -> bool:
    """Whether a setting is required with these values."""
    if declared.required in ("always", "never"):
        return declared.required == "always"
    when = declared.required["when"]
    value = values.get(when["setting"])
    if when.get("nonempty"):
        return bool(value)
    return value in when["in"]


def _filled(
    declared: Declared, recorded: Mapping[str, object] | None, allowed: tuple | None
) -> tuple[object, str] | None:
    """A value nobody gave: an earlier output's, the one allowed, an execution default."""
    if recorded is not None and declared.key in recorded:
        return recorded[declared.key], RECORD
    if declared.required != "never" and allowed is not None and len(allowed) == 1:
        return allowed[0], FIXED
    if not declared.affects_values and declared.outside_entry is None and declared.has_default:
        return declared.default, EXECUTION_DEFAULT
    return None


def resolve(
    given: Mapping[str, object],
    problems: list[InvalidSetting],
    allowed_of: Allowed,
    recorded: Mapping[str, object] | None = None,
) -> EntrySettings:
    """The entry's settings from the ``given`` values (``given_values``), an earlier output's
    ``recorded`` ones and the feature output (``allowed_of``); ``ENTRY_SETTING_INVALID`` for
    every problem of a given value, else ``ENTRY_SETTING_MISSING`` for every required setting
    nothing gives."""
    declared_all = declaration()
    problems = list(problems)
    values: dict[str, object] = {}
    sources: dict[str, str] = {}
    for key, declared in declared_all.items():
        allowed = allowed_values(declared, allowed_of)
        if key in given:
            problem = _problem(declared, given[key], allowed)
            if problem is None:
                values[key], sources[key] = given[key], GIVEN
            elif not str(given[key]).startswith(PLACEHOLDER) or not required(declared, given):
                problems.append(problem)
            continue
        filled = _filled(declared, recorded, allowed)
        if filled is not None:
            values[key], sources[key] = filled
    if problems:
        raise entry_setting_invalid(problems)
    missing = [
        MissingSetting(d.key, _shown(d, allowed_of), d.help)
        for key, d in declared_all.items()
        if key not in values and required(d, values)
    ]
    if missing:
        raise entry_setting_missing("morphocoverage", missing)
    return EntrySettings(values, sources, declared_all)


def _shown(declared: Declared, allowed_of: Allowed) -> tuple[str, ...]:
    """The allowed values as a refusal or a placeholder lists them."""
    allowed = allowed_values(declared, allowed_of)
    return () if allowed is None else tuple(str(v) for v in allowed)


def template(allowed_of: Allowed) -> str:
    """The settings file to fill for a feature output (see the module); TOML that
    ``load_settings`` reads, and ``resolve`` refuses a placeholder left in it."""
    sections: dict[str, dict[str, object]] = {}
    later: list[str] = []
    for key, declared in declaration().items():
        section, name = key.split(".", 1)
        allowed = allowed_values(declared, allowed_of)
        if declared.has_default:
            value: object = declared.default
        elif declared.required != "never" and allowed is not None and len(allowed) == 1:
            value = allowed[0]
        elif declared.required == "always":
            value = f"{PLACEHOLDER} {' | '.join(_shown(declared, allowed_of)) or declared.help}>"
        else:
            if declared.required != "never":
                choices = " | ".join(_shown(declared, allowed_of)) or declared.help
                later.append(f'#   {name} = "{PLACEHOLDER} {choices}>"  ({key})')
            continue
        sections.setdefault(section, {})[name] = value
    text = brick.dumps(sections)
    if later:
        heading = "# Required with some values above: add each that applies under [common]:"
        text += f"\n{heading}\n" + "\n".join(later) + "\n"
    return text
