"""The ``morphocoverage`` command (MorphoBricks-Spec ADR 0007 J2, revision R2; ADR 0011).

Usage::

    morphocoverage run   INPUT [--output DIR] [--settings FILE|OUTPUT]
                         [--set <section>.<key>=<TOML value> ...]
    morphocoverage check INPUT [same options]
    morphocoverage settings -o FILE [--feature-output FEATURE_OUTPUT]

``run`` and ``check`` call ``workflows.entry.run_folder`` (``check`` computes and writes
nothing). ``INPUT`` is a feature brick's output (MorphoFeature's run folder with its
MorphoCoverage export) or a feature table (one CSV, TSV or Parquet file of observations, read
with the settings' ``[entry]``), never a preprocessing run folder. ``check`` on a feature table
is ``check_table`` (Spec ADR 0007 T8): it needs the ``[entry]`` settings that say how to read the
table and the ones the check reads, no other, and prints its ``DataCheck``. ``--settings`` is a
settings file or an earlier output (its recorded settings); ``--set`` changes one value on the
command line, after the file's. ``settings -o FILE`` writes every setting at its default (ADR
0011); with ``--feature-output FEATURE_OUTPUT``, the file to fill for that output, with a
``"<CHOOSE: ...>"`` placeholder for each required setting. ``--run-folder``, the name of the one
contract in every brick, is accepted as its other name (owner decision of 2 December 2026, B7
Q5); giving both is refused (``ENTRY_SETTING_INVALID``).

Exit status: ``0`` done or reused (one JSON object on stdout: ``output``, ``reused``,
``identity``, and ``notes`` when a ``check`` has something to say first; ``check`` lists on
stderr the defaults used for settings left out); ``1`` refused, nothing written (on stderr the
refusal as text, then one JSON object as the last line: ``code``, ``message``, ``fix``,
``subjects``). ``check`` on a feature table writes one JSON object on stdout, ``output`` and
``check`` (``ok``, ``understood``, ``problems``, each ``level``, ``title``, ``where``, ``fix``
and ``code``, and the ``summary`` in full), and exits ``0`` when the data check finds no error;
on a terminal it prints the summary as text instead. It is a data check, not a full preflight:
``run`` may still refuse the other settings, an empty readout or an existing output. When the
check finds an error, it refuses as ``run`` would (``coverage_tables_refused`` on stderr, with
the summary) and exits ``1``. The guided session keeps its own
command, ``python -m morphocoverage.workflows``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from morphobricks_preprocessing import (
    EntryError,
    InvalidSetting,
    entry_error_json,
    entry_setting_invalid,
    refusal_text,
)

from .._condition_ids import PairingRefused
from .._described_shape import TABLES_REFUSED, DescriptionRefused
from ._entry_record import EntryResult
from .entry import (
    changes_of,
    run_folder,
    with_changes,
    write_settings,
)
from .html_report import REPORT_FILE

PROGRAM = "morphocoverage"
REFUSALS = (EntryError, DescriptionRefused, PairingRefused, FileExistsError)


def parser() -> argparse.ArgumentParser:
    """The command line's parser (its actions are the flags the declaration test lists)."""
    main = argparse.ArgumentParser(prog=PROGRAM, description=__doc__.split("\n\n")[0])
    commands = main.add_subparsers(dest="command", required=True)
    for name, text in (
        ("run", "report on a feature output or table"),
        ("check", "check only: on a table, a data check, not a full preflight"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument(
            "feature_output",
            metavar="input",
            help="a feature brick's output folder, or a feature table (.csv, .tsv, .parquet)",
        )
        command.add_argument("--output", help="the output folder (default: next to the input)")
        command.add_argument("--settings", help="a settings file, or an earlier output")
        command.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="SECTION.KEY=VALUE",
            help="one setting, its value in TOML (repeatable)",
        )
    settings = commands.add_parser("settings", help="write a settings file to fill")
    settings.add_argument("-o", "--output", required=True, help="the file to write (TOML)")
    settings.add_argument(
        "--feature-output", help="the feature output (a feature brick's output) to write it for"
    )
    settings.add_argument(
        "--run-folder", help="the same as --feature-output (every brick's name for the input)"
    )
    return main


def _feature_output(arguments: argparse.Namespace) -> str | None:
    """The feature output of ``settings``: ``--feature-output`` or its other name
    ``--run-folder``; both given is refused."""
    if arguments.feature_output is not None and arguments.run_folder is not None:
        reason = "given with --run-folder, its other name"
        fix = "Give the feature output once, with --feature-output."
        raise entry_setting_invalid([InvalidSetting("--feature-output", reason, fix)])
    return arguments.feature_output or arguments.run_folder


def _read(path: Path) -> dict[str, Any]:
    """A settings file as a mapping (TOML, or JSON by suffix)."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    if not isinstance(data, dict):
        raise TypeError(f"{path} must hold a table at the top level")
    return data


def _settings(arguments: argparse.Namespace) -> Any:
    """What the entry is given: the file or earlier output, with the ``--set`` changes."""
    if not arguments.set:
        return arguments.settings
    changes_of(arguments.set)
    if arguments.settings is not None and Path(arguments.settings).is_dir():
        reason = "--set changes a settings file, not an earlier output"
        fix = "Write a settings file (settings -o FILE); give it with --settings, then --set."
        raise entry_setting_invalid([InvalidSetting("--set", reason, fix)])
    base: dict[str, Any] = {}
    if arguments.settings is not None:
        try:
            base = _read(Path(arguments.settings))
        except (OSError, ValueError, TypeError) as error:
            reason, fix = str(error), "Correct the settings file."
            raise entry_setting_invalid([InvalidSetting("settings", reason, fix)]) from error
    return with_changes(base, arguments.set)


def _checked(result: EntryResult, path: str) -> dict[str, Any] | None:
    """The JSON object of a feature table's check (T8); refused as ``run`` refuses it when the
    check finds an error, after the object is printed. On a terminal the check is printed as
    text and there is no object (``None``)."""
    check = result.check
    if sys.stdout.isatty():
        print(check.summary(detail="full"))
        if not check.ok:
            message = f"{Path(path).resolve()}: correct the errors listed above, then check again"
            raise DescriptionRefused(TABLES_REFUSED, message)
        return None
    found = {
        "output": str(result.output),
        "check": {
            "ok": check.ok,
            "understood": list(check.understood),
            "problems": [asdict(problem) for problem in check.problems],
            "summary": check.summary(detail="full"),
        },
    }
    if not check.ok:
        print(json.dumps(found, sort_keys=True), flush=True)  # each problem, for a program
        message = f"{Path(path).resolve()}: {check.summary(detail='full')}"
        raise DescriptionRefused(TABLES_REFUSED, message)
    return found


def _run(arguments: argparse.Namespace) -> dict[str, Any] | None:
    """Run the command; the JSON object written on stdout, if any."""
    if arguments.command == "settings":
        path = write_settings(arguments.output, _feature_output(arguments))
        return {"settings": str(path)}
    result = run_folder(
        arguments.feature_output,
        arguments.output,
        check=arguments.command == "check",
        settings=_settings(arguments),
    )
    if result.check is not None:
        return _checked(result, arguments.feature_output)
    if arguments.command == "check" and (defaults := result.defaults_text()):
        print(defaults, file=sys.stderr)  # for a person; stdout holds the JSON object alone
    return {
        "output": str(result.output),
        "reused": result.reused,
        "identity": result.record["identity"],
        **({"notes": list(result.notes)} if result.notes else {}),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``morphocoverage``; the exit status (0 done or reused, 1 refused)."""
    arguments = parser().parse_args(argv)
    try:
        found = _run(arguments)
    except REFUSALS as error:  # fallback: the refusal is the JSON on stderr, exit 1
        refusal = entry_error_json(error)
        print(refusal_text(refusal), file=sys.stderr)
        print(refusal, file=sys.stderr)  # the last line, for a program (Spec ADR 0007)
        return 1
    if found is not None:
        print(json.dumps(found, sort_keys=True), flush=True)
    if arguments.command == "run":
        print(f"Open first: {Path(found['output']) / REPORT_FILE}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
