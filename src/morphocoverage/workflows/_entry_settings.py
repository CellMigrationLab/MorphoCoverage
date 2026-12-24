"""The settings of the entry on a feature output (MorphoBricks-Spec ADR 0007 RE5, RE6, R2).

ADR 0007's choices are ADR 0011's settings: one settings file (TOML, ``[entry]`` and the other
sections of ``defaults.toml``; ADR 0013) is what a person passes to ``morphocoverage run`` and
gets back in the output (``settings_used.toml``). Written here with MorphoCoverage's own code, as
preprocessing's ``entry_settings`` does for the bricks that pin it:

- **The declaration**: ``defaults.toml`` (``default``, ``unit``, ``help``) plus the static
  ``entry_settings.json`` keyed ``<section>.<key>``: ``type``, ``allowed`` (a list, or
  ``{"from_export": <source>}``: ``object_sets``, ``feature_columns`` or ``observation_units``
  of the feature output), ``required`` (``"always"``, ``"never"`` or ``{"when": {"setting":
  <key>, "nonempty": true}}`` or ``{"when": {"setting": <key>, "in": [...]}}``) and
  ``affects_values``. The two key sets are equal (``declaration``). A ``default`` is one of the
  Spec's closed list (ADR 0007), with its ``spec`` citation: ``entry.design`` alone (ADR 0017).
- **The values and their sources** (``resolve``): ``given`` (read with ADR 0011's
  ``set_values``, nothing added), ``record`` (an earlier output's, each value checked as a
  given one, ``recorded_problems``), ``fixed`` (the one allowed
  value from the feature output), ``spec_default`` (a declared ``default``) or
  ``execution_default`` (``n_jobs``, an execution setting,
  RE7). ``defaults.toml``'s defaults are never applied (R2). Every problem of a given value is one
  ``ENTRY_SETTING_INVALID``; every required setting nothing gives, one ``ENTRY_SETTING_MISSING``.
  ``entry.features = "all"`` is the list of every explainable feature column of the object set
  chosen, and is recorded as that list (``entry.resolve_settings``).
  A key in its place before ADR 0013 (``[common]``, ``[table]``) is refused, a problem for each
  with its new place (``moved_settings``); an earlier output's recorded keys are read under
  their new names. ``[objective]``, ``[rare]`` and ``[calibration]`` are settings like
  ``[entry]``'s (owner decision of 2 December 2026, B7 Q4): off unless given, then used (``Setup``'s
  ``sampling_objective``, ``rare`` and ``calibration``), recorded and part of the identity.
- **The file to fill** (``template``): ``morphocoverage settings -o FILE --feature-output OUTPUT``:
  every value given or defaulted, a ``"<CHOOSE: ...>"`` placeholder with the allowed values for
  each setting that is always required, each conditionally required one as a comment, and each
  optional one, off by default, as a comment naming it.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import get_close_matches
from functools import cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any

from morphobricks_preprocessing import (
    PLACEHOLDER,
    InvalidSetting,
    MissingSetting,
    entry_setting_invalid,
    entry_setting_missing,
)

from .. import _brick_settings as brick
from ..moved_settings import ENTRY, OLD_SETTINGS
from ..settings import DEFAULTS_FILE

DECLARATION_FILE = "entry_settings.json"
GIVEN, RECORD, FIXED, EXECUTION_DEFAULT = "given", "record", "fixed", "execution_default"
SPEC_DEFAULT = "spec_default"
EXPORT_SOURCES = ("object_sets", "feature_columns", "observation_units")
TYPES = ("string", "integer", "number", "boolean", "table", "list[string]", "list[integer]")
_FIELDS = {"type", "allowed", "required", "affects_values", "default", "spec"}
_FIX = "Give one of the allowed values."
FEATURES, ALL = f"{ENTRY}.features", "all"
Allowed = Callable[[str], tuple | None]


class DeclarationError(ValueError):
    """``defaults.toml`` and ``entry_settings.json`` do not make one declaration (row E5)."""


@dataclass(frozen=True)
class Declared:
    """One declared setting: ``key`` (``<section>.<key>``), its ``type``, static ``allowed``
    values or ``from_export`` source, ``required``, ``affects_values``, and ``defaults.toml``'s
    ``help`` and default, applied when not given (``spec_default``) when ``DECLARATION_FILE``
    declares it too."""

    key: str
    type: str
    allowed: tuple | None
    from_export: str | None
    required: Any
    affects_values: bool
    help: str
    has_default: bool
    default: Any
    spec_default: bool = False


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
        "default without its spec" * ("default" in entry and not entry.get("spec")),
        "two defaults" * ("default" in entry and entry["default"] != default.default),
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
        help=default.help,
        has_default=default.has_default,
        default=default.default,
        spec_default="default" in entry,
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

    def entry(self, name: str, default: Any = None) -> Any:
        """The value of ``entry.<name>``, or ``default`` when it has none."""
        return self.values.get(f"{ENTRY}.{name}", default)

    def as_settings(self) -> dict[str, dict[str, object]]:
        """The values as ADR 0011 settings, ``{section: {key: value}}``."""
        sections: dict[str, dict[str, object]] = {}
        for key, value in sorted(self.values.items()):
            section, name = key.split(".", 1)
            sections.setdefault(section, {})[name] = value
        return sections


def given_values(source: str | os.PathLike | Mapping | None) -> tuple[dict, list[InvalidSetting]]:
    """The values a settings file or mapping sets (``<section>.<key>`` -> value), read with
    ADR 0011's ``set_values`` (no default added), and the structure problem, if any: each key
    in its place before ADR 0013 is one, naming its new place (``moved_settings``)."""
    if source is None:
        return {}, []
    moved = OLD_SETTINGS.problems(source)
    if moved:
        return {}, moved
    package = files("morphocoverage").joinpath(DEFAULTS_FILE).read_text(encoding="utf-8")
    try:
        found = brick.set_values(source, brick.read_defaults(tomllib.loads(package)))
    except brick.SettingsError as error:  # fallback: one ENTRY_SETTING_INVALID item
        return {}, [InvalidSetting("settings", str(error), "Correct the settings file.")]
    return {f"{s}.{k}": v for s, entries in found.items() for k, v in entries.items()}, []


def changes_of(items: Sequence[str]) -> dict[str, Any]:
    """The ``--set`` values shaped like a settings file (``_brick_settings.parse_set``, every
    brick's one parser); each malformed item, or a key set twice, refused."""
    try:
        return brick.parse_set(items)
    except brick.SetError as error:
        fix = "Write each once as --set '<section>.<key>=<TOML value>'; quote text."
        parts = [problem.partition(": ") for problem in error.problems]
        problems = [InvalidSetting(item, reason, fix) for item, _, reason in parts]
        raise entry_setting_invalid(problems) from error


def with_changes(settings: dict[str, Any], items: Sequence[str]) -> dict[str, Any]:
    """``settings`` with the ``--set`` items (``changes_of`` accepts them) on top: a whole key is
    replaced, a deeper path keeps the other keys of its table."""
    for path, value in map(brick._set_item, items):
        table = settings
        for key in path[:-1]:
            if not isinstance(table.get(key), dict):
                table[key] = {}
            table = table[key]
        table[path[-1]] = value
    return settings


def moved_on_the_command_line(
    settings: str | os.PathLike | None, changes: Mapping[str, Any]
) -> list[InvalidSetting]:
    """Each key of a settings file and of the ``--set`` changes in its place before ADR 0013,
    with its new place: the file's line to write (not its folder's: a folder takes no
    ``--set``), and the ``--set`` to write."""
    try:
        written = {} if settings is None else brick._read(settings)
    except (OSError, ValueError):  # fallback: the reader that follows refuses the file
        written = {}
    found = OLD_SETTINGS.problems(written)
    return found + OLD_SETTINGS.problems(changes, command_line=True)


def given_checked(
    source: str | os.PathLike | Mapping | None, absent: Mapping[str, str] = MappingProxyType({})
) -> dict[str, object]:
    """The values ``source`` sets (``given_values``), each checked as ``resolve`` checks a given
    value (its type and static allowed values), none required; ``ENTRY_SETTING_INVALID`` for
    every problem, a setting the input does not take (``absent``) included."""
    given, problems = given_values(source)
    declared_all = declaration()
    for key in sorted(given):
        if key in absent:
            problems.append(_absent(key, absent[key]))
            continue
        declared = declared_all[key]
        problem = _problem(declared, given[key], allowed_values(declared, lambda _: None))
        if problem is not None:
            problems.append(problem)
    if problems:
        raise entry_setting_invalid(problems)
    return given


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
    if key == FEATURES and value == ALL:  # entry.resolve_settings names them for a feature output
        reason = '"all" is for a feature output, which lists its features; a table does not say '
        return InvalidSetting(key, f"{reason}which columns are features", "Name each one.")
    if not _type_ok(declared, value):
        return InvalidSetting(key, f"{value!r} is not of type {declared.type}", _FIX)
    items = value if isinstance(value, list) else [value]
    outside = [] if allowed is None else [v for v in items if v not in allowed]
    if outside:
        shown = " | ".join(str(v) for v in allowed)
        if key == FEATURES and isinstance(value, list) and ALL in outside:
            return InvalidSetting(
                key, f"{ALL!r} is not one of {shown}", f'Write features = "{ALL}".'
            )
        close = _closest(outside[0], allowed) if declared.from_export == "feature_columns" else ""
        among = f"the feature names. The closest names: {close}. All the names: " if close else ""
        return InvalidSetting(key, f"{outside[0]!r} is not one of {among}{shown}", _FIX)
    return None


def _closest(name: object, allowed: tuple) -> str:
    """The names most like a feature name that is not there; empty when none is."""
    close = get_close_matches(str(name), [str(v) for v in allowed], n=5, cutoff=0.5)
    return ", ".join(close)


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
    """A value nobody gave: an earlier output's, the one allowed, an execution default, the
    Spec's."""
    if recorded is not None and declared.key in recorded:
        return recorded[declared.key], RECORD
    if declared.required != "never" and allowed is not None and len(allowed) == 1:
        return allowed[0], FIXED
    if not declared.affects_values and declared.has_default:
        return declared.default, EXECUTION_DEFAULT
    if declared.spec_default:
        return declared.default, SPEC_DEFAULT
    return None


def _absent(key: str, reason: str) -> InvalidSetting:
    """A setting this input does not take, given: refused, never ignored."""
    return InvalidSetting(key, reason, "Remove the line.")


REPLAY_FIX = (
    "Copy the earlier output's settings_used.toml, delete {keys} there and give that file as "
    "the settings: an earlier output's settings are taken again only as a whole"
)


def recorded_problems(
    recorded: Mapping[str, object] | None,
    absent: Mapping[str, str] = MappingProxyType({}),
    allowed_of: Allowed = lambda _: None,
) -> list[InvalidSetting]:
    """Each problem of an earlier output's ``recorded`` settings, read as given ones would be
    (owner decision 18 of 7 December 2026; review bn B3): a setting this input does not take
    (``absent``, e.g. ``common.object_set`` from a feature output's run replayed on a table, or
    ``[table]`` the other way), a key this version does not declare, a value of the wrong type
    or outside the allowed values. Nothing recorded is dropped; the fix names the keys to
    delete."""
    declared_all = declaration()
    keys = sorted(k for k in recorded or {} if k in absent or k not in declared_all)
    fix = REPLAY_FIX.format(keys=", ".join(keys))
    problems = []
    for key in sorted(recorded or {}):
        if key in absent:
            problems.append(
                InvalidSetting(key, f"recorded by the earlier output; {absent[key]}", fix)
            )
        elif key not in declared_all:
            reason = "recorded by the earlier output; not a setting of this version"
            problems.append(InvalidSetting(key, reason, fix))
        else:
            declared = declared_all[key]
            assert recorded is not None
            problem = _problem(declared, recorded[key], allowed_values(declared, allowed_of))
            if problem is not None:
                reason = f"recorded by the earlier output; {problem.reason}"
                problems.append(InvalidSetting(key, reason, problem.fix))
    return problems


def resolve(
    given: Mapping[str, object],
    problems: list[InvalidSetting],
    allowed_of: Allowed,
    recorded: Mapping[str, object] | None = None,
    absent: Mapping[str, str] = MappingProxyType({}),
) -> EntrySettings:
    """The entry's settings from the ``given`` values (``given_values``), an earlier output's
    ``recorded`` ones and the input (``allowed_of``); ``ENTRY_SETTING_INVALID`` for every
    problem of a given value, a setting the input does not take (``absent``: key -> why)
    included, else ``ENTRY_SETTING_MISSING`` for every required setting nothing gives."""
    declared_all = {k: d for k, d in declaration().items() if k not in absent}
    problems = list(problems)
    problems += [_absent(key, absent[key]) for key in sorted(absent) if key in given]
    problems += recorded_problems(recorded, absent, allowed_of)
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


def template(allowed_of: Allowed, absent: Mapping[str, str] = MappingProxyType({})) -> str:
    """The settings file to fill for a feature output (see the module), without the settings
    it does not take (``absent``); TOML that ``load_settings`` reads, and ``resolve`` refuses a
    placeholder left in it."""
    sections: dict[str, dict[str, object]] = {}
    later: list[str] = []
    optional: list[str] = []
    for key, declared in declaration().items():
        if key in absent:
            continue
        section, name = key.split(".", 1)
        allowed = allowed_values(declared, allowed_of)
        if declared.has_default:
            value: object = declared.default
        elif declared.required != "never" and allowed is not None and len(allowed) == 1:
            value = allowed[0]
        elif declared.required == "always":
            value = f"{PLACEHOLDER} {' | '.join(_shown(declared, allowed_of)) or declared.help}>"
        else:
            choices = " | ".join(_shown(declared, allowed_of)) or declared.help
            if declared.required != "never":
                later.append(f'#   {name} = "{PLACEHOLDER} {choices}>"  ({key})')
            else:
                optional.append(f"#   [{section}] {name}: {choices}")
            continue
        sections.setdefault(section, {})[name] = value
    text = brick.dumps(sections)
    if FEATURES not in absent:
        note = f'# Instead of a list, features = "{ALL}" names every feature of the object set.'
        text += f"\n{note}\n"
    if later:
        heading = "# Required with some values above: add each that applies under [entry]:"
        text += f"\n{heading}\n" + "\n".join(later) + "\n"
    if optional:
        heading = "# Optional, off unless given: add a line under its section to set it:"
        text += f"\n{heading}\n" + "\n".join(optional) + "\n"
    return text
