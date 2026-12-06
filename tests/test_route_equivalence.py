"""ADR 0014 S6/G10: the command line gives the Python route's outputs and refusals.

``run_folder`` and ``morphocoverage run`` are given one feature output and the same settings;
every file each writes is compared by the Spec's shared rules (``tools/gates/equivalence.py``:
tables bit for bit, records without the run's own timestamps, other files byte for byte, the run
roots replaced; the PDF, answer and report time stamps fixed). Each declared refusal is refused
by both with the same code.
"""

from __future__ import annotations

import datetime

import pytest
from _helpers_entry import certain_identity, feature_output
from equivalence import (
    Volatile,
    assert_routes_identical,
    assert_same_refusal,
    cli_refusal,
    read_output,
)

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
