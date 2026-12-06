"""ADR 0014 S6/G10: the command line gives the Python route's outputs and refusals.

``run_folder`` and ``morphocoverage run`` are given one feature output and the same settings, then
one feature table (Spec ADR 0007 T1-T13: the table input is one more input of the same entry,
ADR 0014 S3);
every file each writes is compared by the Spec's shared rules (``tools/gates/equivalence.py``:
tables bit for bit, records without the run's own timestamps, other files byte for byte, the run
roots replaced; the PDF, answer and report time stamps fixed). Each declared refusal is refused
by both with the same code.
"""

from __future__ import annotations

import contextlib
import datetime
import io
import json

import pytest
from _helpers_entry import certain_identity, feature_output
from _helpers_table import TABLE_SETTINGS, fiber_table
from equivalence import (
    Refusal,
    Volatile,
    assert_routes_identical,
    assert_same_refusal,
    cli_refusal,
    read_output,
)

from morphocoverage import _brick_settings as brick
from morphocoverage.workflows import entry
from morphocoverage.workflows.cli import main

SETTINGS = {"common": {"aim": "population", "features": ["x"], "readout": "x"}}
SET = ['common.aim="population"', 'common.features=["x"]', 'common.readout="x"']
# The register's [[refusals]] code = the --set changes that reach it, and the same settings.
REFUSED = {
    "ENTRY_SETTING_MISSING": ([], {}),
    "ENTRY_SETTING_INVALID": (
        [*SET[1:], 'common.aim="everything"'],
        {"common": {**SETTINGS["common"], "aim": "everything"}},
    ),
}


# The lower-case codes of a feature table (T11) and how each is reached: the table's change and
# the settings' change.
TABLE_REFUSED = {
    "coverage_input_missing": ("missing", {}),
    "coverage_table_unreadable": ("xlsx", {}),
    "coverage_tables_refused": ("", {"select": None}),
}


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


class _FixedClock(datetime.datetime):
    """``datetime`` whose ``now`` is one fixed moment: the answers' and the report's time stamps."""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 6, tzinfo=tz)


def _sets(items) -> list[str]:
    return [part for item in items for part in ("--set", item)]


def test_the_command_line_writes_the_python_route_s_files(tmp_path, capsys, monkeypatch) -> None:
    # Matplotlib stamps each PDF (and the report's embedded figures) with its creation time unless
    # SOURCE_DATE_EPOCH fixes it: the one difference between two runs a second apart.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    # The answers ("saved") and the report's footer are stamped with the time too; the record's own
    # "written_at" is volatile by the shared rules.
    from morphocoverage.workflows import _html_page, guided

    monkeypatch.setattr(guided, "datetime", _FixedClock)
    monkeypatch.setattr(_html_page, "datetime", _FixedClock)
    source = feature_output(tmp_path)
    assert main(["run", str(source), "--output", str(tmp_path / "cli"), *_sets(SET)]) == 0
    python = entry.run_folder(source, tmp_path / "python", settings=SETTINGS).output
    volatile = Volatile().with_roots(source, tmp_path)
    assert_routes_identical(
        {"python": read_output(python, volatile), "cli": read_output(tmp_path / "cli", volatile)}
    )
    capsys.readouterr()


@pytest.mark.parametrize("code", REFUSED)
def test_the_command_line_refuses_as_the_python_route(tmp_path, capsys, code) -> None:
    source = feature_output(tmp_path)
    changes, settings = REFUSED[code]
    assert_same_refusal(
        {
            "run_folder": lambda: entry.run_folder(
                source, tmp_path / "python", settings=settings, check=True
            ),
            "cli": lambda: cli_refusal(
                main, ["check", str(source), "--output", str(tmp_path / "cli"), *_sets(changes)]
            ),
        },
        code=code,
    )
    capsys.readouterr()


def _fixed_time(monkeypatch) -> None:
    """The time stamps and the PDFs' creation dates fixed, as in the feature output's test."""
    from morphocoverage.workflows import _html_page, guided

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    monkeypatch.setattr(guided, "datetime", _FixedClock)
    monkeypatch.setattr(_html_page, "datetime", _FixedClock)


def test_the_command_line_writes_the_python_route_s_files_on_a_feature_table(
    tmp_path, capsys, monkeypatch
) -> None:
    _fixed_time(monkeypatch)
    table = fiber_table(tmp_path / "table")
    settings = brick.save_settings(TABLE_SETTINGS, tmp_path / "settings.toml")
    cli = ["run", str(table), "--output", str(tmp_path / "cli"), "--settings", str(settings)]
    assert main(cli) == 0
    python = entry.run_folder(table, tmp_path / "python", settings=TABLE_SETTINGS).output
    volatile = Volatile().with_roots(table.parent, tmp_path)
    assert_routes_identical(
        {"python": read_output(python, volatile), "cli": read_output(tmp_path / "cli", volatile)}
    )
    capsys.readouterr()


def _code_on_stderr(argv: list[str]) -> Refusal | int:
    """The command line's refusal, its code read from the JSON object it writes on stderr (a
    lower-case coverage_* code, which the shared reader of upper-case codes does not see)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(argv)
    return Refusal(json.loads(err.getvalue())["code"]) if status else status


@pytest.mark.parametrize("code", TABLE_REFUSED)
def test_the_command_line_refuses_a_feature_table_as_the_python_route(tmp_path, code) -> None:
    change, table_change = TABLE_REFUSED[code]
    table = fiber_table(tmp_path / "table")
    if change == "missing":
        table = table.with_name("nothing.csv")
    elif change == "xlsx":
        table = table.rename(table.with_suffix(".xlsx"))
    section = {k: v for k, v in TABLE_SETTINGS["table"].items() if k not in table_change}
    settings = {**TABLE_SETTINGS, "table": section}
    path = brick.save_settings(settings, tmp_path / "settings.toml")
    assert_same_refusal(
        {
            "run_folder": lambda: entry.run_folder(table, settings=settings, check=True),
            "cli": lambda: _code_on_stderr(["check", str(table), "--settings", str(path)]),
        },
        code=code,
    )
    assert not list((tmp_path / "table").glob("*__morphocoverage"))
