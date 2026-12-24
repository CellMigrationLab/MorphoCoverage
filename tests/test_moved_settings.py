"""Settings of MorphoCoverage 0.3 and earlier (MorphoBricks-Spec ADR 0013, amendment of 16
December 2026).

Every key of ``[common]`` and ``[table]`` is in ``[entry]`` now, under the same name; ``[common]``
holds no key of MorphoCoverage's. A file, mapping, ``--set`` or settings-API call that still names
an old place is refused, one line per key with its new place and the line to write; an earlier
output's record is read under the new names, ``design`` (absent before ADR 0017) filled with the
Spec's default. Each moved key is read from its new place, with the tables where it changes them.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from _helpers_entry import SETTINGS, certain_identity, feature_output
from _helpers_table import TABLE_READ, TABLE_RUN, TABLE_SETTINGS, fiber_table
from morphobricks_preprocessing import ENTRY_FILENAME, EntryError, build_record

from morphocoverage import _brick_settings as brick
from morphocoverage import moved_settings
from morphocoverage import settings as mcs
from morphocoverage.workflows import entry
from morphocoverage.workflows._entry_settings import declaration, given_values
from morphocoverage.workflows.cli import main

OLD_COMMON = (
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
"""The keys of ``[common]`` in MorphoCoverage 0.3 (``design`` added on main after it)."""
OLD_TABLE = ("format", "fovs", "columns", "group_cols", "select")
"""The keys of ``[table]`` in MorphoCoverage 0.3."""
OLD_TABLE_SETTINGS = {"common": TABLE_RUN, "table": TABLE_READ}
"""``TABLE_SETTINGS`` as MorphoCoverage 0.3 wrote it."""


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """The fiberfeatures-like table run once with the settings in ``[entry]``."""
    root = tmp_path_factory.mktemp("moved")
    table = fiber_table(root / "run")
    patch = pytest.MonkeyPatch()
    patch.setattr(entry, "brick_identity", certain_identity)
    try:
        result = entry.run_folder(table, settings=TABLE_SETTINGS)
    finally:
        patch.undo()
    return table, result


def _refused(run, *args, **kwargs) -> EntryError:
    with pytest.raises(EntryError) as caught:
        run(*args, **kwargs)
    assert caught.value.code == "ENTRY_SETTING_INVALID", str(caught.value)
    return caught.value


def _lines(error: Exception) -> list[str]:
    return [line for line in str(error).splitlines() if line.startswith("ENTRY_SETTING_INVALID")]


# --- the places -----------------------------------------------------------------------------------


def test_every_key_of_0_3_has_its_place_in_entry() -> None:
    old = {*(f"common.{k}" for k in OLD_COMMON), *(f"table.{k}" for k in OLD_TABLE)}
    assert set(moved_settings.MOVED) == old
    assert all(new == f"entry.{old.split('.', 1)[1]}" for old, new in moved_settings.MOVED.items())
    assert set(moved_settings.MOVED.values()) <= set(declaration())
    sections = {key.split(".", 1)[0] for key in declaration()}
    assert sections == {"entry", "objective", "rare", "calibration", "stopping"}
    assert mcs.declared()["common"] == {}  # no shared key: MorphoCoverage takes none


def test_each_key_given_in_entry_is_read_from_there(tmp_path) -> None:
    """Every moved key, written under ``[entry]`` in a file, is a given value of that key."""
    values = {
        "object_set": "Cells",
        "aim": "population",
        "features": ["x"],
        "readout": "x",
        "observation_unit": "cell",
        "control": {"condition": "ctrl"},
        "control_parents": {"ctrl": "ctrl0"},
        "master_control": "ctrl0",
        "positive": {"condition": "drug"},
        "fingerprint_tolerance": 0.2,
        "rare_label": "mitotic",
        "scales": {"x": "ratio"},
        "experiment": {"drug": "e1"},
        "design": "unpaired",
        "targets": {"drug": ["t1"]},
        "n_jobs": 2,
        "format": "csv",
        "fovs": "fovs.csv",
        "columns": {"condition": "Treatment"},
        "group_cols": ["channel"],
        "select": {"channel": "collagen"},
    }
    assert set(values) == {*OLD_COMMON, *OLD_TABLE}
    path = brick.save_settings({"entry": values}, tmp_path / "settings.toml")
    given, problems = given_values(path)
    assert problems == []
    assert given == {f"entry.{key}": value for key, value in values.items()}


# --- the old places, refused ----------------------------------------------------------------------


def test_a_table_file_of_0_3_is_refused_one_line_per_key_with_its_new_place(tmp_path) -> None:
    table = fiber_table(tmp_path / "t")
    path = tmp_path / "old.toml"
    path.write_text(brick.dumps(OLD_TABLE_SETTINGS), encoding="utf-8")
    for check in (True, False):
        error = _refused(entry.run_folder, table, settings=path, check=check)
        expected = [*(f"common.{k}" for k in TABLE_RUN), *(f"table.{k}" for k in TABLE_READ)]
        assert list(error.subjects) == expected
        lines = _lines(error)
        assert len(lines) == len(expected), str(error)
        assert (
            'common.aim: aim is now entry.aim. Write `aim = "population"` in [entry].' in (lines[0])
        )
        assert 'Write `control = {condition = "ctrl"}` in [entry].' in lines[4]
        assert (
            'table.fovs: fovs is now entry.fovs. Write `fovs = "fovs.csv"` in [entry].'
            in (lines[5])
        )
        assert "morphocoverage settings -o FILE --feature-output OUTPUT" in lines[-1]
        assert "To repeat the run" not in str(error)
    assert sorted(p.name for p in table.parent.iterdir()) == ["features.csv", "fovs.csv"]


def test_a_feature_output_mapping_of_0_3_is_refused(tmp_path) -> None:
    source = feature_output(tmp_path)
    old = {"common": {**SETTINGS["entry"], "n_jobs": 2}}
    error = _refused(entry.run_folder, source, settings=old, check=True)
    assert error.subjects == ("common.aim", "common.features", "common.readout", "common.n_jobs")
    assert "Write `n_jobs = 2` in [entry]." in str(error)
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]


def test_an_empty_or_unknown_table_section_is_refused_naming_entry() -> None:
    (empty,) = moved_settings.OLD_SETTINGS.problems({"table": {}})
    assert (empty.key, empty.reason) == ("table", "the section [table] is now [entry]")
    (unknown,) = moved_settings.OLD_SETTINGS.problems({"table": {"colour": "red"}})
    assert unknown.key == "table.colour" and unknown.reason == "it is not a setting"
    assert moved_settings.OLD_SETTINGS.problems({"common": {}, "entry": {"aim": "both"}}) == []


def test_set_of_an_old_key_is_refused_naming_the_set_to_write(tmp_path, capsys) -> None:
    source = feature_output(tmp_path / "f")
    old = tmp_path / "old.toml"
    old.write_text(brick.dumps({"common": {"n_jobs": 1}}), encoding="utf-8")
    changes = ["--set", 'common.aim="population"', "--set", 'table.select={channel = "x"}']
    arguments = ["check", str(source), "--settings", str(old)]
    assert main([*arguments, *changes]) == 1
    refusal = json.loads(capsys.readouterr().err)
    assert refusal["code"] == "ENTRY_SETTING_INVALID"
    assert refusal["subjects"] == ["common.n_jobs", "common.aim", "table.select"]
    assert "Write `n_jobs = 1` in [entry]." in refusal["fix"]
    assert "Write --set 'entry.aim=\"population\"' instead." in refusal["fix"]
    assert "Write --set 'entry.select={channel = \"x\"}' instead." in refusal["fix"]
    # An output's own settings file: its folder is not offered, since a folder takes no --set.
    old.rename(tmp_path / "settings_used.toml")
    (tmp_path / "morphobricks_entry.json").write_text("{}", encoding="utf-8")
    arguments[-1] = str(tmp_path / "settings_used.toml")
    assert main([*arguments, *changes]) == 1
    fix = json.loads(capsys.readouterr().err)["fix"]
    assert "Write `n_jobs = 1` in [entry]." in fix and "give that folder" not in fix


def test_the_python_settings_api_refuses_an_old_key_with_its_new_place(tmp_path) -> None:
    with pytest.raises(mcs.SettingsError, match=r"common.aim: aim is now entry.aim"):
        mcs.load_settings({"common": {"aim": "both"}})
    loaded = mcs.load_settings({"entry": {"aim": "both"}})
    with pytest.raises(mcs.SettingsError, match=r"Write `fovs = \"f.csv\"` in \[entry\]"):
        mcs.update_settings(loaded, {"table": {"fovs": "f.csv"}})
    for suffix in (".toml", ".json"):
        path = tmp_path / f"old{suffix}"
        with pytest.raises(mcs.SettingsError, match=r"common.readout: .*entry.readout"):
            mcs.save_settings({**loaded, "common": {"readout": "x"}}, path)
        assert not path.exists()
    file = tmp_path / "given.toml"
    file.write_text(brick.dumps(OLD_TABLE_SETTINGS), encoding="utf-8")
    with pytest.raises(mcs.SettingsError, match="table.select"):
        mcs.load_settings(file)


def test_the_python_settings_api_reads_and_writes_the_new_places(tmp_path) -> None:
    loaded = mcs.load_settings({"entry": {"aim": "both", "fovs": "fovs.csv"}})
    assert loaded["common"] == {} and loaded["entry"]["aim"] == "both"
    path = mcs.save_settings(loaded, tmp_path / "settings.toml")
    assert mcs.load_settings(path) == loaded


def test_an_earlier_outputs_settings_file_of_0_3_says_to_give_the_folder(tmp_path) -> None:
    table = fiber_table(tmp_path / "t")
    earlier = tmp_path / "features__morphocoverage"
    earlier.mkdir()
    (earlier / ENTRY_FILENAME).write_text("{}", encoding="utf-8")
    path = earlier / entry.SETTINGS_USED
    path.write_text(brick.dumps(OLD_TABLE_SETTINGS), encoding="utf-8")
    error = _refused(entry.run_folder, table, tmp_path / "out", settings=path)
    assert f"To repeat the run of {earlier}, give that folder" in _lines(error)[-1]
    assert not (tmp_path / "out").exists()


# --- read from the new place, with the tables -----------------------------------------------------


def test_the_run_records_and_writes_the_new_places(ran) -> None:
    _, result = ran
    record = result.record["settings"]
    assert {key.split(".", 1)[0] for key in record} == {"entry"}
    assert record["entry.fovs"]["source"] == "given" and record["entry.aim"]["source"] == "given"
    used = mcs.load_settings(result.output / entry.SETTINGS_USED)
    assert used["common"] == {} and used["entry"]["select"] == {"channel": "collagen"}


def test_fovs_and_select_are_read_from_entry_with_the_tables(ran, tmp_path) -> None:
    """Without ``entry.fovs`` the FOV table is rebuilt: the record and the report say so."""
    table, given = ran
    rebuilt = {"entry": {k: v for k, v in TABLE_SETTINGS["entry"].items() if k != "fovs"}}
    source = entry.open_input(table)
    values = entry.resolve_settings(source, rebuilt)
    with pytest.warns(UserWarning, match="FOV table reconstructed"):
        prepared = entry.prepare(source, values)
    assert prepared.run_folder["fovs_from_observations"] is True
    assert given.record["run_folder"]["fovs_from_observations"] is False
    unselected = {"entry": {k: v for k, v in TABLE_SETTINGS["entry"].items() if k != "select"}}
    found = entry.run_folder(table, tmp_path / "out", settings=unselected, check=True).check
    assert not found.ok  # the channel neither selected nor grouped


def test_design_is_read_from_entry_with_the_tables(ran, tmp_path) -> None:
    table, _ = ran
    unpaired = {"entry": {**TABLE_SETTINGS["entry"], "design": "unpaired"}}
    result = entry.run_folder(table, tmp_path / "unpaired", settings=unpaired)
    design = result.record["settings"]["entry.design"]
    assert (design["value"], design["source"]) == ("unpaired", "given")
    text = (result.output / "report_full.txt").read_text(encoding="utf-8")
    assert 'design = "unpaired"' in text


# --- an earlier output of 0.3, replayed -----------------------------------------------------------


def _as_0_3(output: Path, target: Path) -> Path:
    """A copy of ``output`` whose record names its settings as 0.3 did, without ``design``."""
    shutil.copytree(output, target)
    path = target / ENTRY_FILENAME
    record = json.loads(path.read_text(encoding="utf-8"))
    old = {new: old for old, new in moved_settings.MOVED.items()}
    record["settings"] = {
        old[key]: value for key, value in record["settings"].items() if key != "entry.design"
    }
    assert "common.aim" in record["settings"] and "table.fovs" in record["settings"]
    fields = ("brick", "run_folder", "source", "resolver", "settings", "outputs", "execution")
    record["identity"] = build_record(**{k: record[k] for k in fields})["identity"]
    path.write_text(json.dumps(record, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    (target / entry.SETTINGS_USED).write_text(brick.dumps(OLD_TABLE_SETTINGS), encoding="utf-8")
    return target


def test_an_earlier_output_of_0_3_is_replayed_under_the_new_names(ran, tmp_path) -> None:
    """Its recorded keys are read under their new names and ``design`` is the Spec's default:
    the same identity, so the output of the same run is reused, and a new folder gets the same
    report."""
    table, result = ran
    earlier = _as_0_3(result.output, tmp_path / "earlier")
    again = entry.run_folder(table, result.output, settings=earlier)
    assert again.reused and again.record["identity"] == result.record["identity"]
    fresh = entry.run_folder(table, tmp_path / "fresh", settings=earlier)
    settings = fresh.record["settings"]
    assert settings["entry.design"]["source"] == "spec_default"
    assert settings["entry.design"]["value"] == "paired"
    assert settings["entry.fovs"] == {
        "value": "fovs.csv",
        "source": "record",
        "affects_values": True,
    }
    assert fresh.record["identity"] == result.record["identity"]
    for name in ("report_full.txt", "report_short.txt"):
        before = (result.output / name).read_text(encoding="utf-8")
        assert (fresh.output / name).read_text(encoding="utf-8") == before
