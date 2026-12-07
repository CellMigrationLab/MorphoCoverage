"""The ``morphocoverage`` command (Spec ADR 0007 J2, R2): run, check, settings, exit status."""

from __future__ import annotations

import json

import pytest
from _helpers_entry import certain_identity, feature_output
from _helpers_table import fiber_table

from morphocoverage.workflows import entry
from morphocoverage.workflows.cli import main

SET = ['common.aim="population"', 'common.features=["x"]', 'common.readout="x"']


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


def _sets(*items: str) -> list[str]:
    return [part for item in items for part in ("--set", item)]


def test_check_reports_on_stdout_and_writes_nothing(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    assert main(["check", str(source), *_sets(*SET)]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["reused"] is False and len(found["identity"]) == 64
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]


def test_a_refusal_is_one_json_object_on_stderr_and_exit_1(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    assert main(["run", str(source)]) == 1
    refusal = json.loads(capsys.readouterr().err)
    assert refusal["code"] == "ENTRY_SETTING_MISSING"
    assert refusal["subjects"] == ["common.aim", "common.features"]
    assert set(refusal) == {"code", "message", "fix", "subjects"}
    # Neither a feature output nor a file (Spec ADR 0007 T1, amendment of 5 December 2026).
    assert main(["run", str(tmp_path / "nothing"), *_sets(*SET)]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "coverage_input_missing"


def test_set_changes_a_settings_file_and_a_malformed_value_is_refused(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    path = tmp_path / "s.toml"
    path.write_text('[common]\naim = "both"\nfeatures = ["x"]\nreadout = "x"\n', encoding="utf-8")
    assert main(["check", str(source), "--settings", str(path), *_sets(SET[0])]) == 0
    capsys.readouterr()
    assert main(["check", str(source), *_sets("common.aim=population")]) == 1
    refusal = json.loads(capsys.readouterr().err)
    assert refusal["code"] == "ENTRY_SETTING_INVALID" and "TOML" in refusal["message"]


def test_settings_writes_the_defaults_or_the_file_to_fill(tmp_path, capsys) -> None:
    source = feature_output(tmp_path)
    assert main(["settings", "-o", str(tmp_path / "all.toml")]) == 0
    assert "[objective]" in (tmp_path / "all.toml").read_text(encoding="utf-8")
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
    refusal = json.loads(capsys.readouterr().err)
    assert refusal["code"] == "ENTRY_SETTING_INVALID"
    assert refusal["subjects"] == ["--feature-output"]
    assert not (tmp_path / "both.toml").exists()


def test_the_help_names_feature_output_first(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["settings", "--help"])
    shown = capsys.readouterr().out
    assert shown.index("--feature-output") < shown.index("--run-folder")


def test_a_missing_setting_names_the_command_that_writes_this_inputs_file(tmp_path, capsys) -> None:
    """ENTRY_SETTING_MISSING's fix names MorphoCoverage's own command (#674), never the stale
    ``--run-folder RUN``: ``--feature-output`` for a feature output, none for a table."""
    source = feature_output(tmp_path)
    table = fiber_table(tmp_path / "t")
    expected = {
        str(source): "morphocoverage settings -o FILE --feature-output FEATURE_OUTPUT writes",
        str(table): "morphocoverage settings -o FILE writes",
    }
    for path, writes in expected.items():
        assert main(["run", path]) == 1
        refusal = json.loads(capsys.readouterr().err)
        assert refusal["code"] == "ENTRY_SETTING_MISSING"
        assert writes in refusal["fix"] and writes in refusal["message"]
        assert "--run-folder" not in refusal["message"]
    assert refusal["fix"] == (  # the table's, the last: no flag after FILE
        "Give each once (settings=, --settings FILE, or --set <section>.<key>=<value>; "
        "morphocoverage settings -o FILE writes one to fill)."
    )


def test_settings_for_a_folder_without_an_export_names_the_table_route(tmp_path, capsys) -> None:
    folder = tmp_path / "experiment"
    folder.mkdir()
    assert main(["settings", "-o", str(tmp_path / "s.toml"), "--feature-output", str(folder)]) == 1
    refusal = json.loads(capsys.readouterr().err)
    assert refusal["code"] == "coverage_export_missing"
    assert "feature tables only" not in refusal["message"]
    assert "morphocoverage settings -o FILE writes every setting" in refusal["message"]
