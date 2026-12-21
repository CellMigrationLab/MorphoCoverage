"""``tools/compare_entry_outputs.py diff`` refuses two runs whose differences would prove
nothing: other environments, tools or fixtures, or output files changed since their run (#689)."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "compare_entry_outputs", ROOT / "tools" / "compare_entry_outputs.py"
)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

RECORD = {
    "provenance": {
        "commit": "c",
        "src_tree": "t",
        "python": "3.11.18",
        "platform": "Linux",
        "dependencies": {"numpy": "2.1", "scipy": "1.14"},
    },
    "tool_sha256": "tool",
    "fixtures_sha256": "fixtures",
}


@pytest.fixture
def runs(tmp_path):
    """Two runs of every case with the same outputs, one refused alike in both."""
    for side in ("base", "head"):
        folder = tmp_path / side
        cases = {}
        for case in tool.CASES[1:]:
            output = folder / "outputs" / case
            output.mkdir(parents=True)
            (output / "tests.csv").write_text("feature,p\narea,0.5\n")
            cases[case] = {"files": tool.manifest(output)}
        cases[tool.CASES[0]] = {"refused": "TABLES_REFUSED", "message": ""}
        _write(folder, {**copy.deepcopy(RECORD), "cases": cases})
    return tmp_path / "base", tmp_path / "head"


def _write(folder: Path, record: dict) -> None:
    (folder / "record.json").write_text(json.dumps(record))


def _record(folder: Path) -> dict:
    return json.loads((folder / "record.json").read_text())


def test_two_runs_of_one_environment_are_compared(runs):
    found = tool.diff(*runs)["cases"]
    assert found[tool.CASES[0]] == {"base": "TABLES_REFUSED", "head": "TABLES_REFUSED"}
    assert all(found[case]["differ"] == [] for case in tool.CASES[1:])


@pytest.mark.parametrize(
    ("name", "value", "said"),
    [
        ("python", "3.12.1", "differ in python: 3.11.18 and 3.12.1"),
        ("platform", "macOS", "differ in platform: Linux and macOS"),
        (
            "dependencies",
            {"numpy": "2.2", "scipy": "1.14", "numba": "0.60"},
            "differ in dependencies: numba None and 0.60, numpy 2.1 and 2.2$",
        ),
        ("platform", None, "does not record its platform"),
    ],
)
def test_two_environments_are_refused_and_named(runs, name, value, said):
    record = _record(runs[1])
    record["provenance"][name] = value
    _write(runs[1], record)
    with pytest.raises(SystemExit, match=said):
        tool.diff(*runs)


@pytest.mark.parametrize("change", ["edited", "added", "removed"])
def test_outputs_changed_since_their_run_are_refused(runs, change):
    output = runs[1] / "outputs" / tool.CASES[1]
    if change == "edited":
        (output / "tests.csv").write_text("feature,p\narea,0.04\n")
    elif change == "added":
        (output / "extra.csv").write_text("x\n")
    else:
        (output / "tests.csv").unlink()
    with pytest.raises(SystemExit, match=f"the head run's outputs of {tool.CASES[1]} are not"):
        tool.diff(*runs)
