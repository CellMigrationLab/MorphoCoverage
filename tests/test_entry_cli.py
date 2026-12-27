"""The ``morphocoverage`` command (Spec ADR 0007 J2, R2): run, check, settings, exit status."""

from __future__ import annotations

import json
import re
import tomllib

import pytest
from _helpers_entry import certain_identity, feature_output

from morphocoverage.workflows import entry
from morphocoverage.workflows.cli import _settings, main, parser

SET = ['entry.aim="population"', 'entry.features=["x"]', 'entry.readout="x"']


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _sets(*items: str) -> list[str]:
    return [part for item in items for part in ("--set", item)]


def test_check_reports_on_stdout_and_writes_nothing(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    assert main(["check", str(source), *_sets(*SET)]) == 0
    shown = capsys.readouterr()
    found = json.loads(shown.out)
    assert found["reused"] is False and len(found["identity"]) == 64
    # Spec ADR 0007 A16: the settings left at a default are listed, never the ones chosen.
    assert "2 settings were left out" in shown.err
    assert '[entry] design = "paired", n_jobs = 0' in shown.err and "aim" not in shown.err
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]


def test_the_check_of_a_table_is_text_on_a_terminal(tmp_path, capsys, monkeypatch) -> None:
    """A person read the summary as one escaped JSON line; a program still gets the JSON."""
    path = tmp_path / "t.csv"
    path.write_text("condition,biological_repeat,x\nctrl,r1,1.0\ndrug,r1,2.0\n", encoding="utf-8")
    assert main(["check", str(path), *_sets(*SET)]) == 0
    assert json.loads(capsys.readouterr().out)["check"]["ok"]
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert main(["check", str(path), *_sets(*SET)]) == 0
    assert "What was understood\n" in capsys.readouterr().out
    assert main(["check", str(path)]) == 1
    shown = capsys.readouterr()
    assert 'features = ["area"], control = {condition = "control"}' in " ".join(shown.out.split())
    last = shown.err.splitlines()[-1]
    assert json.loads(last)["code"] == "coverage_tables_refused" and "\\n" not in shown.err


def test_a_refusal_is_one_json_object_on_stderr_and_exit_1(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    assert main(["run", str(source)]) == 1
    refusal = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert refusal["code"] == "ENTRY_SETTING_MISSING"
    assert refusal["subjects"] == ["entry.aim", "entry.features"]
    assert set(refusal) == {"code", "message", "fix", "subjects"}
    # Neither a feature output nor a file (Spec ADR 0007 T1, amendment of 5 December 2026).
    assert main(["run", str(tmp_path / "nothing"), *_sets(*SET)]) == 1
    assert json.loads(capsys.readouterr().err.splitlines()[-1])["code"] == "coverage_input_missing"


def test_set_changes_a_settings_file_and_a_malformed_value_is_refused(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    path = tmp_path / "s.toml"
    path.write_text('[entry]\naim = "both"\nfeatures = ["x"]\nreadout = "x"\n', encoding="utf-8")
    assert main(["check", str(source), "--settings", str(path), *_sets(SET[0])]) == 0
    capsys.readouterr()
    assert main(["check", str(source), *_sets("entry.aim=population")]) == 1
    refusal = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert refusal["code"] == "ENTRY_SETTING_INVALID" and "TOML" in refusal["message"]


@pytest.mark.parametrize(
    ("items", "said"),
    [
        (['entry.aim="population"', 'entry.aim="both"'], "also set by"),
        (['entry.aim="population"\nreadout="y"'], "more than one value"),
        (["aim=1"], "names no section"),
    ],
)
def test_set_is_read_by_the_shared_parser(tmp_path, capsys, items, said) -> None:
    """A key set twice kept the last value, and a second line in one ``--set`` was dropped."""
    source = feature_output(tmp_path)
    assert main(["check", str(source), *_sets(*SET[1:], *items)]) == 1
    refusal = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert refusal["code"] == "ENTRY_SETTING_INVALID" and said in refusal["message"]


@pytest.mark.parametrize(
    ("item", "select"),
    [
        ('entry.select={channel="x"}', {"channel": "x"}),
        ('entry.select.channel="x"', {"channel": "x", "stain": "z"}),
    ],
)
def test_set_replaces_a_whole_table_and_keeps_the_rest_of_one_named_in_part(
    tmp_path, item, select
) -> None:
    path = tmp_path / "s.toml"
    path.write_text('[entry.select]\nchannel = "y"\nstain = "z"\n', encoding="utf-8")
    arguments = parser().parse_args(["check", "t.csv", "--settings", str(path), "--set", item])
    assert _settings(arguments) == {"entry": {"select": select}}


def test_settings_writes_the_defaults_or_the_file_to_fill(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    assert main(["settings", "-o", str(tmp_path / "all.toml")]) == 0
    text = (tmp_path / "all.toml").read_text(encoding="utf-8")
    assert "[objective]" in text and tomllib.loads(text)["entry"] == {
        "design": "paired",
        "n_jobs": 0,
    }
    filled = tomllib.loads(re.sub(r"(?m)^# (?=\w+ = )", "", text))["entry"]
    assert {"aim", "features", "readout", "observation_unit", "control"} < set(filled)
    target = tmp_path / "fill.toml"
    assert main(["settings", "-o", str(target), "--run-folder", str(source)]) == 0
    assert "<CHOOSE:" in target.read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["settings", "-o", str(target), "--run-folder", str(source)]) == 1


@pytest.mark.parametrize("flag", ["--feature-output", "--run-folder"])
def test_the_feature_output_has_two_names_and_both_are_refused(tmp_path, capsys, flag) -> None:
    source = feature_output(tmp_path)
    target = tmp_path / "fill.toml"
    assert main(["settings", "-o", str(target), flag, str(source)]) == 0
    assert 'object_set = "Cells"' in target.read_text(encoding="utf-8")
    capsys.readouterr()
    both = ["--feature-output", str(source), "--run-folder", str(source)]
    assert main(["settings", "-o", str(tmp_path / "both.toml"), *both]) == 1
    refusal = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert refusal["code"] == "ENTRY_SETTING_INVALID"
    assert refusal["subjects"] == ["--feature-output"]
    assert not (tmp_path / "both.toml").exists()


def test_the_help_names_feature_output_first(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["settings", "--help"])
    shown = capsys.readouterr().out
    assert shown.index("--feature-output") < shown.index("--run-folder")


def test_settings_for_a_folder_without_an_export_names_the_table_route(tmp_path, capsys) -> None:
    folder = tmp_path / "experiment"
    folder.mkdir()
    assert main(["settings", "-o", str(tmp_path / "s.toml"), "--feature-output", str(folder)]) == 1
    refusal = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert refusal["code"] == "coverage_export_missing"
    assert "feature tables only" not in refusal["message"]
    assert "morphocoverage settings -o FILE writes every setting" in refusal["message"]


def test_a_refusal_is_text_first_and_the_json_object_is_the_last_line(tmp_path, capsys) -> None:
    """A person reads the text; an agent or script reads the last line (Spec ADR 0007)."""
    from morphobricks_preprocessing import refusal_text

    assert main(["check", str(tmp_path / "missing"), *_sets(*SET)]) == 1
    captured = capsys.readouterr()
    *before, last = captured.err.splitlines()
    refusal = json.loads(last)
    assert {"code", "message", "fix", "subjects"} <= set(refusal) and captured.out == ""
    assert before == refusal_text(last).splitlines() and before[0] == f"Refused: {refusal['code']}"
