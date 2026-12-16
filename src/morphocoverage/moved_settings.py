"""The settings that stood in ``[common]`` and ``[table]`` until 0.3, and their place now.

MorphoBricks-Spec ADR 0013 and its amendment of 16 December 2026: every key of the run on a
feature output or a feature table is an entry key, in ``[entry]`` under the same name: the
object set, the guided session's answers, ``design`` (ADR 0017), ``n_jobs`` and the five keys
that say how to read a feature table. ``[common]`` holds the keys several bricks' entries share
(``channel_ids``, ``device``, ``keep_border_objects``), none of which MorphoCoverage takes, so it
is empty. ``[objective]``, ``[rare]`` and ``[calibration]`` stay.

A settings file, a mapping or a ``--set`` that still names an old place is refused, never read in
part or ignored: one problem for each old key, with its new place and the line to write
(:func:`moved_problems`). The record of an earlier output is different: nobody can correct it,
and it must describe the same run as before, so its keys are read under their new names
(:func:`renamed`).
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

COMMON, TABLE, ENTRY = "common", "table", "entry"
ENTRY_FILENAME = "morphobricks_entry.json"
"""The record of an entry output (Spec ADR 0007), beside its ``settings_used.toml``."""
COMMON_KEYS = (
    "object_set",
    "aim",
    "features",
    "readout",
    "observation_unit",
    "control",
    "control_parents",
    "master_control",
    "positive",
    "fingerprint_tolerance",
    "rare_label",
    "scales",
    "experiment",
    "design",
    "targets",
    "n_jobs",
)
"""The keys of ``[common]`` until 0.3, each in ``[entry]`` now."""
TABLE_KEYS = ("format", "fovs", "columns", "group_cols", "select")
"""The keys of ``[table]`` until 0.3, each in ``[entry]`` now."""
MOVED: Mapping[str, str] = {
    **{f"{COMMON}.{key}": f"{ENTRY}.{key}" for key in COMMON_KEYS},
    **{f"{TABLE}.{key}": f"{ENTRY}.{key}" for key in TABLE_KEYS},
}
"""Each old ``common.<key>`` and ``table.<key>`` and its new place."""
TEMPLATE_HINT = (
    "`morphocoverage settings -o FILE --feature-output OUTPUT` writes a new file to fill."
)


class Moved(NamedTuple):
    """One refused key: ``key`` as written, ``reason`` and ``fix`` (the line to write)."""

    key: str
    reason: str
    fix: str


def toml_value(value: object) -> str:
    """Return ``value`` as TOML writes it on one line (an inline table for a mapping)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        items = ", ".join(f"{key} = {toml_value(item)}" for key, item in value.items())
        return f"{{{items}}}"
    if isinstance(value, list | tuple):
        return f"[{', '.join(toml_value(item) for item in value)}]"
    return json.dumps(value, ensure_ascii=False, default=str)


def _problem(old: str, value: object, command_line: bool) -> Moved:
    """The refusal of one old key: its new place and the line to write."""
    section, key = old.split(".", 1)
    new = MOVED[old]
    reason = f"{key} is now {new}" if section == COMMON else f"[{TABLE}] is now [{ENTRY}]"
    if command_line:
        return Moved(old, reason, f"Write --set '{new}={toml_value(value)}'.")
    return Moved(old, reason, f"Write `{key} = {toml_value(value)}` in [{ENTRY}].")


def moved_problems(
    settings: Mapping[str, Any], *, replay: str = "", command_line: bool = False
) -> list[Moved]:
    """Return the refusal of every old key ``settings`` holds: one problem for each key.

    ``replay`` is an earlier output whose ``settings_used.toml`` this is: the folder itself can
    still be given. ``command_line`` says the keys came from ``--set``. A key of ``[common]``
    that never was MorphoCoverage's is left to the settings' own check.
    """
    problems: list[Moved] = []
    common = settings.get(COMMON)
    if isinstance(common, Mapping):
        found = [f"{COMMON}.{key}" for key in common if f"{COMMON}.{key}" in MOVED]
        problems += [_problem(old, common[old.split(".", 1)[1]], command_line) for old in found]
    if TABLE in settings:
        table = settings[TABLE]
        if isinstance(table, Mapping) and table:
            for key, value in table.items():
                old = f"{TABLE}.{key}"
                if old in MOVED:
                    problems.append(_problem(old, value, command_line))
                else:
                    keys = ", ".join(TABLE_KEYS)
                    reason = f"[{TABLE}] is now [{ENTRY}], and {key} is not a setting"
                    problems.append(Moved(old, reason, f"Remove it. The table's keys are {keys}."))
        else:
            reason = f"[{TABLE}] is now [{ENTRY}]"
            problems.append(Moved(TABLE, reason, f"Remove [{TABLE}]."))
    if not problems or command_line:
        return problems
    again = (
        f" To repeat the run of {replay}, give that folder as the settings instead of this file."
        if replay
        else ""
    )
    last = problems[-1]
    return [*problems[:-1], Moved(last.key, last.reason, f"{last.fix} {TEMPLATE_HINT}{again}")]


def message(problems: list[Moved]) -> str:
    """Return the problems as the text of one refusal, a line for each key."""
    return "\n".join(f"{problem.key}: {problem.reason}. {problem.fix}" for problem in problems)


def written(source: object) -> tuple[Mapping[str, Any], str]:
    """Return ``(what a settings file or mapping holds, the earlier output it is in, or "")``.

    A file that cannot be read gives nothing here: the reader that follows refuses it.
    """
    if isinstance(source, Mapping):
        return source, ""
    if not isinstance(source, str | os.PathLike) or not Path(source).is_file():
        return {}, ""
    path = Path(source)
    replay = str(path.parent) if (path.parent / ENTRY_FILENAME).is_file() else ""
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    except (OSError, ValueError):  # fallback: an unreadable file is refused by the reader next
        return {}, replay
    return (data, replay) if isinstance(data, Mapping) else ({}, replay)


def problems_of(source: object, *, command_line: bool = False) -> list[Moved]:
    """Return the refusal of every old key a settings file or mapping holds (see the module)."""
    data, replay = written(source)
    return moved_problems(data, replay=replay, command_line=command_line)


def renamed(recorded: Mapping[str, object]) -> dict[str, object]:
    """Return an earlier output's recorded settings (``<section>.<key>`` -> value) under today's
    names. An output of 0.3 or earlier recorded every key its run read; ``design`` is absent
    before ADR 0017 and its run was paired, the Spec's default the entry fills in."""
    return {MOVED.get(key, key): value for key, value in recorded.items()}


__all__ = [
    "COMMON_KEYS",
    "ENTRY",
    "MOVED",
    "TABLE_KEYS",
    "TEMPLATE_HINT",
    "Moved",
    "message",
    "moved_problems",
    "problems_of",
    "renamed",
    "toml_value",
    "written",
]
