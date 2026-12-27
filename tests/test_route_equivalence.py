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
import shutil
import zipfile

import pytest
from _helpers_entry import certain_identity, feature_output
from _helpers_table import TABLE_READ, TABLE_RUN, TABLE_SETTINGS, fiber_table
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
from morphocoverage.workflows.table_input import check_table

SETTINGS = {"entry": {"aim": "population", "features": ["x"], "readout": "x"}}
SET = ['entry.aim="population"', 'entry.features=["x"]', 'entry.readout="x"']
# The register's [[refusals]] code = the --set changes that reach it, and the same settings.
REFUSED = {
    "ENTRY_SETTING_MISSING": ([], {}),
    "ENTRY_SETTING_INVALID": (
        [*SET[1:], 'entry.aim="everything"'],
        {"entry": {**SETTINGS["entry"], "aim": "everything"}},
    ),
}


# The lower-case codes of a feature table (T11) and how each is reached: the table's change, the
# settings' change and the command. A table that fails its data check is refused by run; its check
# returns the DataCheck (T8, #674; test_the_command_line_prints_the_python_route_s_check).
TABLE_REFUSED = {
    "coverage_input_missing": ("missing", {}, "check"),
    "coverage_table_unreadable": ("xlsx", {}, "check"),
    "coverage_tables_refused": ("", {"select": None}, "run"),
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
    return Refusal(json.loads(err.getvalue().splitlines()[-1])["code"]) if status else status


@pytest.mark.parametrize("code", TABLE_REFUSED)
def test_the_command_line_refuses_a_feature_table_as_the_python_route(tmp_path, code) -> None:
    change, table_change, command = TABLE_REFUSED[code]
    table = fiber_table(tmp_path / "table")
    if change == "missing":
        table = table.with_name("nothing.csv")
    elif change == "xlsx":
        table = table.rename(table.with_suffix(".xlsx"))
    section = {k: v for k, v in TABLE_READ.items() if k not in table_change}
    settings = {"entry": {**TABLE_RUN, **section}}
    path = brick.save_settings(settings, tmp_path / "settings.toml")
    assert_same_refusal(
        {
            "run_folder": lambda: entry.run_folder(
                table, settings=settings, check=command == "check"
            ),
            "cli": lambda: _code_on_stderr([command, str(table), "--settings", str(path)]),
        },
        code=code,
    )
    assert not list((tmp_path / "table").glob("*__morphocoverage"))


@pytest.mark.parametrize("select", [True, False])
def test_the_command_line_prints_the_python_route_s_check(tmp_path, select) -> None:
    """``morphocoverage check <table>`` prints the ``DataCheck`` that ``run_folder(check=True)``
    returns, which is ``check_table``'s, with the table's settings and the keys the check
    reads only (T8, #674); a table that fails it (the channel not selected) is refused with it."""
    table = fiber_table(tmp_path / "table")
    section = TABLE_READ if select else {"fovs": "fovs.csv"}
    settings = {"entry": {"features": TABLE_RUN["features"], **section}}
    path = brick.save_settings(settings, tmp_path / "settings.toml")
    python = entry.run_folder(table, settings=settings, check=True).check
    assert python == check_table(table, settings) and python.ok is select
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(["check", str(table), "--settings", str(path)])
    assert status == (0 if select else 1)
    if not select:  # once, in the refusal
        refusal = json.loads(err.getvalue().splitlines()[-1])
        assert out.getvalue() == "" and python.summary(detail="full") in refusal["message"]
        return
    printed = json.loads(out.getvalue())["check"]
    assert printed["summary"] == python.summary(detail="full")
    assert printed["ok"] is python.ok
    assert [p["title"] for p in printed["problems"]] == [p.title for p in python.problems]
    assert not list((tmp_path / "table").glob("*__morphocoverage"))


def test_the_guided_session_writes_the_python_route_s_files(tmp_path, monkeypatch) -> None:
    """``guide`` on the tables of a feature output, continuing from the answers ``run_folder``
    saved for them (the same tables and the same settings), writes the same report files
    through the entry's writer (``_entry_report.write_report``): the scan, the answers, the
    short and full text, the page and its figures; its archive holds exactly those files."""
    _fixed_time(monkeypatch)
    from morphocoverage.workflows import guide
    from morphocoverage.workflows._guided_tables import tagged
    from morphocoverage.workflows.guided import ANSWERS_FILE

    source = feature_output(tmp_path)
    python = entry.run_folder(source, tmp_path / "python", settings=SETTINGS).output
    exported = entry.read_set(entry.open_feature_output(source), "Cells")
    tables = entry.read_tables(exported)
    description = entry.read_experiment(exported.coverage, tables.fovs)
    guided = tmp_path / "guided"
    guided.mkdir()
    shutil.copy(python / ANSWERS_FILE, guided / ANSWERS_FILE)
    typed = ["continue", "1"]  # continue with the saved answers; run the report now
    result = guide(
        tables.objects,
        tables.fovs,
        folder=guided,
        ask=lambda prompt: typed.pop(0),
        say=lambda text: None,
        feature_tables=tagged(tables.tables),
        description=description,
        n_jobs=1,
    )
    assert not typed and result.report is not None
    # The writer's archive option: the folder's other files, byte for byte (a zip stamps each
    # member with its file's time, which no route fixes, so it is checked here, then removed).
    with zipfile.ZipFile(result.archive) as archive:
        zipped = {name: archive.read(name) for name in archive.namelist()}
    result.archive.unlink()
    files = [p for p in guided.rglob("*") if p.is_file()]
    assert zipped == {f"guided/{p.relative_to(guided).as_posix()}": p.read_bytes() for p in files}
    # What only the entry's run writes (owner decision 101), its record of the feature output and
    # its settings file, is left out ([[excluded_outputs]]); every report file is compared.
    volatile = Volatile(files=["morphobricks_entry.json", "settings_used.toml"])
    volatile = volatile.with_roots(source, tmp_path)
    outputs = {"python": read_output(python, volatile), "guided": read_output(guided, volatile)}
    assert "report.html" in outputs["guided"] and len(outputs["guided"]) == len(outputs["python"])
    assert_routes_identical(outputs)
