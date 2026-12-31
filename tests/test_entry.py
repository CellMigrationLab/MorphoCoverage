"""The entry on a feature output (MorphoBricks-Spec ADR 0007 E8, with E4-E6 on its own output).

A synthetic feature output (``_helpers_entry``: the golden MorphoFeature export of ``v03``) is
reported on once per module; every other test checks, refuses or reuses against a copy of that
output, so the suite computes the report a few times only.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from _helpers_entry import (
    SET,
    SETTINGS,
    certain_identity,
    coverage_record,
    feature_output,
    write_manifest,
    write_record,
)
from morphobricks_preprocessing import (
    ENTRY_FILENAME,
    EntryError,
    EntryIdentityWarning,
    brick_identity,
    check_entry_record,
    output_files,
    publish,
    staging_folder,
)

import morphocoverage
from morphocoverage import described
from morphocoverage.workflows import entry
from morphocoverage.workflows._entry_measured import failed_note
from morphocoverage.workflows._entry_report import SCAN_FILE
from morphocoverage.workflows._entry_settings import declaration
from morphocoverage.workflows.guided import ANSWERS_FILE, Answers, load_answers
from morphocoverage.workflows.setup import Setup


@pytest.fixture(autouse=True)
def _certain(monkeypatch):
    """The installed code's identity, certain (the suite runs from the source tree)."""
    monkeypatch.setattr(entry, "brick_identity", certain_identity)


@pytest.fixture(scope="module")
def computed(tmp_path_factory):
    """One feature output and the entry's output on it (computed once)."""
    root = tmp_path_factory.mktemp("entry")
    source = feature_output(root)
    patch = pytest.MonkeyPatch()
    patch.setattr(entry, "brick_identity", certain_identity)
    try:
        result = entry.run_folder(source, settings=SETTINGS)
    finally:
        patch.undo()
    return source, result


def _copy(computed, tmp_path: Path) -> Path:
    """A copy of the computed output, to change without touching the module's."""
    target = tmp_path / "copy__morphocoverage"
    shutil.copytree(computed[1].output, target)
    return target


def _refused(code: str, *args, **kwargs) -> Exception:
    with pytest.raises((EntryError, described.DescriptionRefused)) as caught:
        entry.run_folder(*args, **kwargs)
    assert caught.value.code == code, str(caught.value)
    return caught.value


# --- the first run and its output -----------------------------------------------------------


def test_the_output_is_next_to_the_feature_output_and_its_record_is_last(computed) -> None:
    source, result = computed
    assert result.output == source.resolve().parent / f"{source.name}__morphocoverage"
    assert not result.reused
    names = {p.name for p in result.output.iterdir()}
    assert {"report.html", "report_short.txt", "report_full.txt", "scan.txt", ANSWERS_FILE,
            entry.SETTINGS_USED, ENTRY_FILENAME} <= names  # fmt: skip
    record = check_entry_record(result.output / ENTRY_FILENAME)
    assert record["identity"] == result.record["identity"]
    assert record["outputs"] == output_files(result.output)
    assert not list(source.parent.glob(".*staging*"))


def test_the_record_holds_the_inputs_digests_and_the_settings_with_their_sources(computed) -> None:
    record = computed[1].record
    tables = record["run_folder"]["tables"]
    assert sorted(tables) == [
        f"coverage/{SET}/coverage.json",
        f"coverage/{SET}/fovs.csv",
        f"coverage/{SET}/objects.csv",
        f"coverage/{SET}/tables/shape.csv",
    ]
    assert record["run_folder"]["object_set"] == SET
    assert record["resolver"] == {} and record["locations"] == {}
    assert record["source"] == {"feature_output_identity": None}
    settings = record["settings"]
    assert {k: v["source"] for k, v in settings.items()} == {
        "entry.aim": "given",
        "entry.features": "given",
        "entry.readout": "given",
        "entry.design": "spec_default",
        "entry.object_set": "fixed",
        "entry.observation_unit": "fixed",
        "entry.n_jobs": "execution_default",
    }
    assert settings["entry.observation_unit"]["value"] == "object"
    assert settings["entry.n_jobs"]["affects_values"] is False
    assert record["execution"]["n_jobs"] == 1


def test_the_saved_answers_are_the_recorded_settings(computed) -> None:
    output = computed[1].output
    answers = load_answers(output)
    assert (answers.aim, answers.features, answers.readout) == ("population", ["x"], "x")
    assert answers.observation_unit == "object"
    assert answers.dataset["description"]  # the export is described
    used = (output / entry.SETTINGS_USED).read_text(encoding="utf-8")
    assert 'object_set = "Cells"' in used and "n_jobs = 0  # default" in used


def test_the_python_entry_has_every_bricks_name() -> None:
    assert morphocoverage.run_folder is entry.run_folder
    assert "run_folder" in morphocoverage.__all__


# --- E4: asked once ------------------------------------------------------------------------


def test_a_call_without_settings_names_every_missing_setting_at_once(tmp_path) -> None:
    source = feature_output(tmp_path)
    error = _refused("ENTRY_SETTING_MISSING", source)
    assert error.subjects == ("entry.aim", "entry.features")
    assert "entry.features (Cells__area | x)" in str(error)
    assert not (tmp_path / f"{source.name}__morphocoverage").exists()


def test_the_file_to_fill_then_the_settings_reproduce_the_output(computed, tmp_path) -> None:
    source, result = computed
    path = entry.write_settings(tmp_path / "fill.toml", source)
    text = path.read_text(encoding="utf-8")
    assert 'aim = "<CHOOSE: population | fingerprint | both | label | fingerprint_label>"' in text
    assert 'object_set = "Cells"' in text and "#   readout =" in text
    assert '# Instead of a list, features = "all" names every' in text
    _refused("ENTRY_SETTING_MISSING", source, tmp_path / "out", settings=path)
    filled = text.replace(text.split("aim = ")[1].split("\n")[0], '"population"')
    filled = filled.replace(filled.split("features = ")[1].split("\n")[0], '["x"]')
    filled = filled.replace(
        'observation_unit = "object"\n', 'observation_unit = "object"\nreadout = "x"\n'
    )
    assert "[objective] objective: population | distribution" in filled  # optional, named
    path.write_text(filled, encoding="utf-8")
    again = entry.run_folder(source, result.output, settings=path)
    assert again.reused and again.record["identity"] == result.record["identity"]
    from_output = entry.run_folder(source, result.output, settings=result.output)
    assert from_output.reused
    with pytest.raises(FileExistsError):
        entry.write_settings(path, source)


def test_settings_from_an_earlier_output_are_recorded_as_such(computed, tmp_path) -> None:
    source, result = computed
    checked = entry.run_folder(source, tmp_path / "new", settings=result.output, check=True)
    sources = {k: v["source"] for k, v in checked.record["settings"].items()}
    assert sources["entry.aim"] == "record" and sources["entry.readout"] == "record"
    assert checked.record["identity"] == result.record["identity"]
    assert not (tmp_path / "new").exists()


# --- E5: no hidden default ---------------------------------------------------------------


def test_the_declaration_is_complete_and_declares_one_spec_default() -> None:
    from morphocoverage.settings import declared

    raw = json.loads(
        (Path(morphocoverage.__file__).parent / "entry_settings.json").read_text(encoding="utf-8")
    )
    # The one Spec default of ADR 0007's closed list (ADR 0017 UD2), its source cited.
    assert {k: v["default"] for k, v in raw.items() if "default" in v} == {"entry.design": "paired"}
    assert "ADR 0017" in raw["entry.design"]["spec"]
    keys = {f"{s}.{k}" for s, entries in declared().items() for k in entries}
    assert set(declaration()) == keys == set(raw)


def test_every_answer_field_is_a_setting_or_a_fact_of_the_tables() -> None:
    from morphocoverage.settings import declared

    common = declared()["entry"]
    fields = {f.name for f in dataclasses.fields(Answers)}
    assert fields == set(entry.ANSWER_SETTINGS) | set(entry.ANSWER_FACTS)
    assert not set(entry.ANSWER_SETTINGS) & set(entry.ANSWER_FACTS)
    table = {"format", "fovs", "columns", "group_cols", "select"}  # how a feature table is read
    assert set(common) == {*entry.ANSWER_SETTINGS, "object_set", "images", "n_jobs", *table}
    assert declared()["common"] == {}  # no shared key (Spec ADR 0013): MorphoCoverage takes none
    assert [k for k in entry.ANSWER_SETTINGS if common[k].has_default] == ["design"]
    assert common["design"].default == Setup(readout="x").design == "paired"
    assert common["n_jobs"].default == Setup(readout="x").n_jobs


def test_every_command_line_flag_is_a_path_or_the_settings() -> None:
    from morphocoverage.workflows._entry_inventory import COMMAND_FLAGS
    from morphocoverage.workflows.cli import parser

    commands = parser()._subparsers._group_actions[0].choices
    flags = {name: {a.dest for a in c._actions} - {"help"} for name, c in commands.items()}
    assert flags == {
        "run": {"feature_output", "output", "settings", "set"},
        "check": {"feature_output", "output", "settings", "set"},
        "settings": {"output", "feature_output", "run_folder"},
    }
    assert flags == {name: set(found) for name, found in COMMAND_FLAGS.items()}


# --- E5: the declaration inventory of the full Setup (owner, 2 December 2026, B7 Q6) ---------


def test_every_setup_field_is_in_the_inventory_with_its_kind() -> None:
    from morphocoverage.workflows import _entry_inventory as inventory

    assert set(inventory.SETUP_FIELDS) == {f.name for f in dataclasses.fields(Setup)}
    assert {item.kind for item in inventory.SETUP_FIELDS.values()} <= set(inventory.KINDS)
    for name, item in inventory.SETUP_FIELDS.items():
        assert bool(item.settings) == (item.kind in (inventory.SETTING, inventory.FROM_SETTINGS))
        assert item.why, name


def test_the_inventory_names_every_declared_setting_and_only_those() -> None:
    from morphocoverage.workflows import _entry_inventory as inventory

    named = {key for item in inventory.SETUP_FIELDS.values() for key in item.settings}
    assert named | set(inventory.OTHER_SETTINGS) == set(declaration())


def test_a_fixed_field_is_setups_default_in_every_entry_run(computed) -> None:
    from morphocoverage.workflows import _entry_inventory as inventory

    source = entry.open_feature_output(computed[0])
    defaults = {f.name: f.default for f in dataclasses.fields(Setup)}
    fixed = {k: v for k, v in inventory.SETUP_FIELDS.items() if v.fixed}
    assert fixed and all(item.value == defaults[name] for name, item in fixed.items())
    for settings in (SETTINGS, CONFIGURED):
        setup = entry.prepare(source, entry.resolve_settings(source, settings)).setup
        assert {name: getattr(setup, name) for name in fixed} == {
            name: item.value for name, item in fixed.items()
        }


@pytest.mark.parametrize(
    "name",
    sorted(f.name for f in dataclasses.fields(Setup) if f"entry.{f.name}" not in declaration()),
)
def test_a_setup_field_that_is_no_common_setting_is_refused_never_ignored(computed, name) -> None:
    settings = {"entry": {**SETTINGS["entry"], name: 1}}
    error = _refused("ENTRY_SETTING_INVALID", computed[0], settings=settings, check=True)
    assert name in str(error)


def test_every_run_folder_parameter_is_in_the_inventory() -> None:
    import inspect

    from morphocoverage.workflows._entry_inventory import RUN_FOLDER_PARAMETERS

    assert list(inspect.signature(entry.run_folder).parameters) == list(RUN_FOLDER_PARAMETERS)


# --- E6: rerun -----------------------------------------------------------------------------


def test_a_second_identical_call_reuses_and_writes_nothing(computed) -> None:
    source, result = computed
    before = {p: p.stat().st_mtime_ns for p in result.output.rglob("*")}
    again = entry.run_folder(source, settings=SETTINGS)
    assert again.reused and again.output == result.output
    assert {p: p.stat().st_mtime_ns for p in result.output.rglob("*")} == before


def test_one_changed_setting_is_another_identity_named(computed, tmp_path) -> None:
    source = computed[0]
    target = _copy(computed, tmp_path)
    changed = {"entry": {**SETTINGS["entry"], "features": ["x", "Cells__area"]}}
    error = _refused("ENTRY_OUTPUT_EXISTS", source, target, settings=changed)
    assert "settings.entry.features" in error.subjects


def test_an_execution_setting_is_not_identity(computed) -> None:
    source = computed[0]
    faster = {"entry": {**SETTINGS["entry"], "n_jobs": 2}}
    assert entry.run_folder(source, settings=faster, check=True).reused


def test_a_changed_table_is_another_identity_and_a_moved_one_is_not(computed, tmp_path) -> None:
    source, result = computed
    moved = tmp_path / "elsewhere" / source.name
    shutil.copytree(source, moved)
    assert entry.run_folder(moved, result.output, settings=SETTINGS, check=True).reused
    shape = moved / "coverage" / SET / "tables" / "shape.csv"
    table = pd.read_csv(shape)
    table.loc[0, "x"] += 1.0
    table.to_csv(shape, index=False)
    write_manifest(moved)  # as MorphoFeature records a run written again
    error = _refused("ENTRY_OUTPUT_EXISTS", moved, result.output, settings=SETTINGS)
    assert f"run_folder.tables.coverage/{SET}/tables/shape.csv" in error.subjects


def test_a_changed_library_is_another_identity(computed, monkeypatch) -> None:
    def other_numpy(distribution: str, brick_id: str) -> dict:
        found = certain_identity(distribution, brick_id)
        found["libraries"]["numpy"] = {**found["libraries"]["numpy"], "version": "0.0"}
        return found

    monkeypatch.setattr(entry, "brick_identity", other_numpy)
    error = _refused("ENTRY_OUTPUT_EXISTS", computed[0], settings=SETTINGS, check=True)
    assert "brick.libraries.numpy.version" in error.subjects


@pytest.mark.parametrize("change", ["edited", "extra", "link", "no_record"])
def test_an_output_that_is_not_as_recorded_is_incomplete(computed, tmp_path, change) -> None:
    target = _copy(computed, tmp_path)
    if change == "edited":
        (target / "report_short.txt").write_text("changed\n", encoding="utf-8")
    elif change == "extra":
        (target / "notes.txt").write_text("mine\n", encoding="utf-8")
    elif change == "link":
        os.symlink(target / "scan.txt", target / "scan_link.txt")
    else:
        (target / ENTRY_FILENAME).unlink()
    _refused("ENTRY_OUTPUT_INCOMPLETE", computed[0], target, settings=SETTINGS)
    assert (target / "report.html").exists()  # never removed


def test_an_uncertain_identity_is_never_reused(computed, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(entry, "brick_identity", brick_identity)  # the source tree's
    error = _refused("ENTRY_IDENTITY_UNCERTAIN", computed[0], settings=SETTINGS, check=True)
    assert "Install a released morphocoverage" in str(error)
    first = entry.run_folder(computed[0], tmp_path / "first", settings=SETTINGS, check=True)
    assert first.record["brick"]["uncertain"]  # a first run computes, recorded uncertain


def test_an_output_written_under_an_uncertain_identity_says_so(computed, monkeypatch, tmp_path):
    """preprocessing's writer warns when it writes an output that will never be reused."""
    monkeypatch.setattr(entry, "brick_identity", brick_identity)  # the source tree's
    with pytest.warns(EntryIdentityWarning, match="will never be reused"):
        entry.run_folder(computed[0], tmp_path / "uncertain", settings=SETTINGS)


def test_another_entry_version_is_uncertain(computed, tmp_path) -> None:
    target = _copy(computed, tmp_path)
    record = json.loads((target / ENTRY_FILENAME).read_text(encoding="utf-8"))
    record["entry_version"] = 2
    (target / ENTRY_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    _refused("ENTRY_IDENTITY_UNCERTAIN", computed[0], target, settings=SETTINGS)


def test_of_two_publications_one_wins_and_no_staging_is_left(tmp_path) -> None:
    target = tmp_path / "out"
    first, second = staging_folder(target), staging_folder(target)
    for folder in (first, second):
        (folder / ENTRY_FILENAME).write_text("{}\n", encoding="utf-8")
    assert publish(first, target) is True
    assert publish(second, target) is False
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


# --- the output's place ----------------------------------------------------------------------


def test_the_output_is_never_inside_the_feature_output_nor_a_file(computed, tmp_path) -> None:
    source = computed[0]
    error = _refused("ENTRY_OUTPUT_PLACE", source, source / "inside", settings=SETTINGS)
    assert "is inside the run folder" in str(error)  # preprocessing's text: the feature output
    afile = tmp_path / "file"
    afile.write_text("", encoding="utf-8")
    _refused("ENTRY_OUTPUT_PLACE", source, afile, settings=SETTINGS)
    nested = computed[1].output / "inner"
    _refused("ENTRY_OUTPUT_PLACE", source, nested, settings=SETTINGS)


# --- settings refused ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("common", "subject"),
    [
        ({"nope": 1}, "settings"),
        ({"features": ["area"]}, "entry.features"),
        ({"aim": "most"}, "entry.aim"),
        ({"readout": "Cells__area"}, "settings"),  # not one of the features: Answers refuses
        ({"n_jobs": "two"}, "entry.n_jobs"),
        ({"observation_unit": "cell"}, "entry.observation_unit"),  # the export records object
        ({"rare_label": "<CHOOSE: a column>"}, "entry.rare_label"),
    ],
)
def test_every_problem_of_a_given_setting_is_refused(computed, common, subject) -> None:
    settings = {"entry": {**SETTINGS["entry"], **common}}
    error = _refused("ENTRY_SETTING_INVALID", computed[0], settings=settings, check=True)
    assert subject in error.subjects


def _with_embedding(root: Path) -> Path:
    """The feature output with a second table, an embedding (``e0``, ``e1``)."""
    source = feature_output(root)
    export, record = source / "coverage" / SET, coverage_record(source)
    shape = pd.read_csv(export / "tables" / "shape.csv")
    deep = shape.drop(columns=["x", "Cells__area"]).assign(e0=shape["x"], e1=-shape["x"])
    deep.to_csv(export / "tables" / "deep.csv", index=False)
    units = {"e0": "1", "e1": "1"}
    record["tables"]["deep"] = {
        "file": "tables/deep.csv", "tag": "non-explainable", "units": units
    }  # fmt: skip
    write_record(export, record)
    write_manifest(source)
    return source


def test_all_the_features_are_recorded_by_name_as_if_named_one_by_one(tmp_path) -> None:
    source = _with_embedding(tmp_path)
    named, every = (
        entry.run_folder(
            source, settings={"entry": {**SETTINGS["entry"], "features": features}}, check=True
        ).record
        for features in (["Cells__area", "x"], "all")
    )
    recorded = every["settings"]["entry.features"]["value"]
    assert list(recorded) == ["Cells__area", "x"]  # not the embedding's columns
    assert every["settings"] == named["settings"] and every["identity"] == named["identity"]


def test_all_the_features_of_an_object_set_not_chosen_asks_for_the_set_alone(tmp_path) -> None:
    source = feature_output(tmp_path)
    shutil.copytree(source / "coverage" / SET, source / "coverage" / "Nuclei")
    export, record = source / "coverage" / "Nuclei", coverage_record(source)
    write_record(export, {**record, "object_set": "Nuclei"})
    write_manifest(source)
    settings = {"entry": {**SETTINGS["entry"], "features": "all"}}
    error = _refused("ENTRY_SETTING_MISSING", source, settings=settings, check=True)
    assert "entry.object_set" in error.subjects and "entry.features" not in error.subjects


POSITIONS = ("Cells__center_x", "DNA__Cells__peak_y", "Cells__box_minimum_x", "Cells__label")


@pytest.fixture(scope="module")
def with_positions(tmp_path_factory):
    """A feature output that also holds positions, a label and the area of a bounding box."""
    source = feature_output(tmp_path_factory.mktemp("positions"))
    path = source / "coverage" / SET / "tables" / "shape.csv"
    shape, record = pd.read_csv(path), coverage_record(source)
    for i, name in enumerate((*POSITIONS, "Cells__box_area")):
        shape[name] = shape["x"] * (i + 2) + shape.index % 7
        record["tables"]["shape"]["units"][name] = "pixels"
    shape.to_csv(path, index=False)
    write_record(source / "coverage" / SET, record)
    write_manifest(source)
    return source


def _notes_of_check(source, tmp_path, **settings):
    """The features recorded by a check with these settings, its identity and its notes."""
    given = {"entry": {**SETTINGS["entry"], **settings}}
    found = entry.run_folder(source, tmp_path / "none", settings=given, check=True)
    features = list(found.record["settings"]["entry.features"]["value"])
    return features, found.record["identity"], found.notes


def test_all_leaves_out_positions_and_identifiers_and_says_so(with_positions, tmp_path) -> None:
    names, identity, notes = _notes_of_check(with_positions, tmp_path, features="all")
    assert names == ["Cells__area", "x", "Cells__box_area"]
    assert notes[0].startswith("4 columns of the feature output are not tested, as they say")
    assert all(name in notes[0] for name in POSITIONS)
    assert _notes_of_check(with_positions, tmp_path, features=names) == (names, identity, notes)


def test_a_position_the_user_names_is_tested(with_positions, tmp_path) -> None:
    typed = ["x", "Cells__center_x"]
    names, _, notes = _notes_of_check(with_positions, tmp_path, features=typed)
    assert names == typed and not any("not tested" in note for note in notes)
    names, _, notes = _notes_of_check(
        with_positions, tmp_path, features="all", readout="Cells__center_x"
    )
    assert "Cells__center_x" in names and notes[0].startswith("3 columns")


def test_the_check_says_when_a_side_has_too_few_fields(tmp_path) -> None:
    source = feature_output(tmp_path)
    export = source / "coverage" / SET
    assert not _notes_of_check(source, tmp_path)[2]  # 7 fields a side or more
    for table in ("objects.csv", "fovs.csv", "tables/shape.csv"):
        frame = pd.read_csv(export / table)
        kept = frame["position_id"].isin(["img0", "img1"]) | (frame["condition"] != "CTRL")
        frame[kept].to_csv(export / table, index=False)
    write_manifest(source)
    (note,) = _notes_of_check(source, tmp_path)[2]
    assert "needs at least 5 fields a side" in note and "the fewest here is 2." in note


def test_a_wrong_feature_name_is_refused_with_the_closest_names(computed) -> None:
    settings = {"entry": {**SETTINGS["entry"], "features": ["area"]}}
    error = _refused("ENTRY_SETTING_INVALID", computed[0], settings=settings, check=True)
    assert "The closest names: Cells__area. All the names: Cells__area | x" in str(error)
    for names in (["all"], ["x", "all"], ["area", "all"]):
        settings = {"entry": {**SETTINGS["entry"], "features": names}}
        error = _refused("ENTRY_SETTING_INVALID", computed[0], settings=settings, check=True)
        assert 'Write features = "all".' in str(error)


# --- [objective], [rare] and [calibration]: settings like [entry]'s (owner, 2 December 2026) ---

CONFIGURED = {
    "entry": {**SETTINGS["entry"], "aim": "both", "fingerprint_tolerance": 0.2},
    "objective": {"objective": "balanced"},
    "rare": {
        "detection_probability": 0.9,
        "min_fov_occurrences": 2,
        "phenotype": "mitotic",
        "object_prevalence": 0.05,
    },
    "calibration": {"fov_counts": [5], "draws": 3, "random_state": 0},
    "stopping": {
        "rules": [{"rule": "FixedFOVStrategy", "target_fovs": 4}],
        "watched": [{"rule": "FixedObjectStrategy", "target_objects": 30}],
        "planned_repeats": 3,
        "min_fovs": 3,
    },
}


@pytest.fixture(scope="module")
def configured(computed, tmp_path_factory):
    """The entry's output with [objective], [rare] and [calibration] given (computed once)."""
    target = tmp_path_factory.mktemp("configured") / "out"
    patch = pytest.MonkeyPatch()
    patch.setattr(entry, "brick_identity", certain_identity)
    try:
        return entry.run_folder(computed[0], target, settings=CONFIGURED)
    finally:
        patch.undo()


def test_the_other_sections_are_recorded_given_and_in_the_identity(configured) -> None:
    settings = configured.record["settings"]
    for section in ("objective", "rare", "calibration", "stopping"):
        for key, value in CONFIGURED[section].items():
            recorded = settings[f"{section}.{key}"]
            # Only a live session reads the watched rules and the planned repeats.
            affects = section != "stopping" or key in ("rules", "min_fovs")
            assert recorded["source"] == "given" and recorded["affects_values"] is affects
            found = recorded["value"]
            assert (list(found) if isinstance(value, list) else found) == value
    used = (configured.output / entry.SETTINGS_USED).read_text(encoding="utf-8")
    assert 'rules = [{rule = "FixedFOVStrategy", target_fovs = 4}]' in used
    assert "[rare]\n" in used and 'objective = "balanced"' in used and "fov_counts = [5]" in used


def test_the_other_sections_are_the_setups_fields_the_library_takes(computed) -> None:
    from morphocoverage import ObjectiveConfig, RareTarget, SamplingObjective
    from morphocoverage.settings import calibration_settings
    from morphocoverage.strategies import FixedFOVStrategy, FixedObjectStrategy

    source = entry.open_feature_output(computed[0])
    prepared = entry.prepare(source, entry.resolve_settings(source, CONFIGURED))
    setup = prepared.setup
    assert setup.sampling_objective is SamplingObjective.BALANCED
    assert setup.rare == RareTarget(**CONFIGURED["rare"])
    assert setup.calibration == calibration_settings(CONFIGURED)
    assert setup.objective() == ObjectiveConfig("balanced", rare=setup.rare)
    assert setup.rules == (FixedFOVStrategy(4),)
    assert setup.watched_rules == (FixedObjectStrategy(30),) and setup.planned_repeats == 3
    assert setup.min_fovs == 3


def test_the_other_sections_change_the_report(computed, configured) -> None:
    # E3: the values reach the report (beside the identity): the rare target, the objective
    # a stop needs, and the calibration's check of the next-field prediction.
    text = (configured.output / "report_full.txt").read_text(encoding="utf-8")
    plain = (computed[1].output / "report_full.txt").read_text(encoding="utf-8")
    for line in (
        "Rare phenotype: mitotic, present in 5% of objects",
        "a stop needs the targets of the declared objective, balanced",
        "Check on this dataset: from 5 random fields",
        "fixed 4 fields",
    ):
        assert line in " ".join(text.split()), line
        assert line not in " ".join(plain.split()), line


def test_the_other_sections_rerun_reuse_and_a_changed_value_is_named(configured) -> None:
    source = configured.record["run_folder"]["path"]
    again = entry.run_folder(source, configured.output, settings=CONFIGURED, check=True)
    assert again.reused
    for section, key, value in (
        ("objective", "objective", "all"),
        ("rare", "phenotype", "dividing"),
        ("calibration", "draws", 4),
        ("stopping", "rules", [{"rule": "FixedFOVStrategy", "target_fovs": 5}]),
    ):
        changed = {**CONFIGURED, section: {**CONFIGURED[section], key: value}}
        error = _refused(
            "ENTRY_OUTPUT_EXISTS", source, configured.output, settings=changed, check=True
        )
        assert f"settings.{section}.{key}" in error.subjects


def test_the_watched_rules_are_not_identity_and_a_run_says_they_are_unused(configured) -> None:
    watched = [{"rule": "FixedFOVStrategy", "target_fovs": 9}]
    stopping = {**CONFIGURED["stopping"], "watched": watched, "planned_repeats": 4}
    changed = {**CONFIGURED, "stopping": stopping}
    source = configured.record["run_folder"]["path"]
    with pytest.warns(UserWarning, match=r"\[stopping\] watched is not used here"):
        again = entry.run_folder(source, configured.output, settings=changed)
    assert again.reused


def test_an_other_section_given_is_identity_even_at_the_derived_value(computed) -> None:
    # population is the objective aim = population makes: given, it is still a setting.
    given = {**SETTINGS, "objective": {"objective": "population"}}
    error = _refused("ENTRY_OUTPUT_EXISTS", computed[0], settings=given, check=True)
    assert "settings.objective.objective" in error.subjects


@pytest.mark.parametrize(
    ("section", "values", "named"),
    [
        ("objective", {"objective": "most"}, "objective.objective"),
        ("objective", {"objective": "rare_discovery"}, "rare component"),  # no rare target
        ("rare", {"phenotype": "mitotic"}, "rare"),  # not a whole RareTarget
        ("calibration", {"draws": 3}, "calibration"),
        ("stopping", {"rules": [{"rule": "FixedFOVStrategy"}]}, "needs target_fovs"),
        (
            "stopping",
            {"rules": [{"rule": "FixedObjectStrategy", "target_objects": 30}]},
            "counts cells",
        ),
        ("stopping", {"rules": "FixedFOVStrategy"}, "list[table]"),
        ("calibration", {"fov_counts": [2], "draws": 3, "random_state": 0}, "min_fovs"),
    ],
)
def test_an_other_section_the_setup_refuses_is_invalid(computed, section, values, named) -> None:
    settings = {**SETTINGS, section: values}
    error = _refused("ENTRY_SETTING_INVALID", computed[0], settings=settings, check=True)
    assert named in str(error)


def test_a_calibration_below_the_definitions_minimum_is_refused_before_computing(computed) -> None:
    settings = {**CONFIGURED, "calibration": {**CONFIGURED["calibration"], "fov_counts": [2]}}
    error = _refused("ENTRY_SETTING_INVALID", computed[0], settings=settings, check=True)
    assert "min_fovs" in str(error)


# --- E8: the structure checks, before anything is computed -----------------------------------


def test_a_run_folder_in_place_of_a_feature_output_is_refused(tmp_path) -> None:
    run = tmp_path / "experiment_MorphoBricks_Preprocessing"
    run.mkdir()
    (run / "run_manifest.json").write_text("{}", encoding="utf-8")
    # Neither a feature output nor a file (Spec ADR 0007 T1, amendment of 5 December 2026).
    _refused(described.INPUT_MISSING, run, settings=SETTINGS)
    assert sorted(p.name for p in tmp_path.iterdir()) == [run.name]


def _broken(tmp_path: Path, change) -> Path:
    source = feature_output(tmp_path)
    export = source / "coverage" / SET
    record = coverage_record(source)
    change(export, record)
    if record:
        write_record(export, record)
    write_manifest(source)  # the change as MorphoFeature would have written it
    return source


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda e, r: r.update(schema_version=2), described.COVERAGE_VERSION_UNKNOWN),
        (lambda e, r: r.update(exported=False), described.NOT_EXPORTED),
        (lambda e, r: r["experiment"].pop("conditions"), described.MALFORMED),
        (lambda e, r: r.pop("tables"), described.EXPORT_MALFORMED),
        (lambda e, r: r.update(table_format="xlsx"), described.EXPORT_MALFORMED),
        (lambda e, r: (e / "objects.csv").unlink(), described.EXPORT_MISSING),
        (
            lambda e, r: r["tables"]["shape"].update(file="../../../elsewhere.csv"),
            described.EXPORT_MALFORMED,
        ),
    ],
    ids=["version", "not_exported", "block", "no_tables", "format", "no_objects", "escape"],
)
def test_a_malformed_export_is_refused_with_its_code(tmp_path, change, code) -> None:
    source = _broken(tmp_path, change)
    _refused(code, source, settings=SETTINGS)
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]


# --- the export verified against run_manifest.json (owner, 2 December 2026, B7 Q7) -------------


def _shape_changed(export: Path) -> None:
    """One byte of the feature table changed after MorphoFeature wrote it."""
    shape = export / "tables" / "shape.csv"
    data = bytearray(shape.read_bytes())
    data[-2] = ord("7") if data[-2] != ord("7") else ord("8")
    shape.write_bytes(bytes(data))


@pytest.mark.parametrize("name", ["coverage.json", "objects.csv", "fovs.csv", "tables/shape.csv"])
def test_a_file_changed_after_the_manifest_is_refused_naming_it(tmp_path, name) -> None:
    source = feature_output(tmp_path)
    path = source / "coverage" / SET / name
    path.write_bytes(path.read_bytes() + b"\n")
    error = _refused(described.EXPORT_MALFORMED, source, settings=SETTINGS)
    assert f"coverage/{SET}/{name}" in str(error) and "SHA-256" in str(error)
    assert sorted(p.name for p in tmp_path.iterdir()) == [source.name]


def test_one_changed_byte_is_refused_before_any_value_is_read(tmp_path, monkeypatch) -> None:
    from morphocoverage.workflows import _entry_export

    source = feature_output(tmp_path)
    _shape_changed(source / "coverage" / SET)
    read: list[str] = []
    original = _entry_export.verified_read

    def spy(output, path, what, parse):
        def parsed(handle):  # called only once the bytes are verified
            read.append(str(path))
            return parse(handle)

        return original(output, path, what, parsed)

    monkeypatch.setattr(_entry_export, "verified_read", spy)
    error = _refused(described.EXPORT_MALFORMED, source, settings=SETTINGS, check=True)
    assert f"coverage/{SET}/tables/shape.csv" in str(error)
    assert read and not [p for p in read if p.endswith("shape.csv")]


@pytest.mark.parametrize("missing", ["entry", "digest", "manifest", "files"])
def test_a_missing_digest_is_refused_naming_the_file(tmp_path, missing) -> None:
    source = feature_output(tmp_path)
    manifest_path = source / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    named = f"coverage/{SET}/fovs.csv"
    if missing == "entry":
        del manifest["files"][named]
    elif missing == "digest":
        del manifest["files"][named]["sha256"]
    elif missing == "files":
        del manifest["files"]
        named = "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if missing == "manifest":
        manifest_path.unlink()
        named = "run_manifest.json"
    error = _refused(described.EXPORT_MALFORMED, source, settings=SETTINGS, check=True)
    assert named in str(error)


def test_a_description_that_does_not_fit_the_fov_table_is_refused(tmp_path) -> None:
    def other_id(export: Path, record: dict) -> None:
        fovs = pd.read_csv(export / "fovs.csv", dtype=str)
        fovs.loc[fovs["condition"] == "CTRL", "condition_id"] = "DrugA"
        fovs.to_csv(export / "fovs.csv", index=False)

    source = _broken(tmp_path, other_id)
    _refused(described.DISAGREES, source, settings=SETTINGS)


def test_tables_the_data_check_refuses_are_refused(tmp_path) -> None:
    def no_position(export: Path, record: dict) -> None:
        fovs = pd.read_csv(export / "fovs.csv", dtype=str)
        fovs.loc[0, "position_id"] = fovs.loc[1, "position_id"]
        fovs.to_csv(export / "fovs.csv", index=False)

    source = _broken(tmp_path, no_position)
    _refused(described.TABLES_REFUSED, source, settings=SETTINGS)


def test_a_parquet_export_is_read_like_a_csv_one(computed, tmp_path) -> None:
    pytest.importorskip("pyarrow")
    source = feature_output(tmp_path, table_format="parquet")
    checked = entry.run_folder(source, settings=SETTINGS, check=True)
    tables = checked.record["run_folder"]["tables"]
    assert f"coverage/{SET}/tables/shape.parquet" in tables


def test_several_object_sets_make_the_set_a_required_setting(tmp_path) -> None:
    source = feature_output(tmp_path)
    shutil.copytree(source / "coverage" / SET, source / "coverage" / "Nuclei")
    write_manifest(source)
    error = _refused("ENTRY_SETTING_MISSING", source, settings=SETTINGS)
    assert "entry.object_set (Cells | Nuclei)" in str(error)
    chosen = {"entry": {**SETTINGS["entry"], "object_set": "Nuclei"}}
    checked = entry.run_folder(source, settings=chosen, check=True)
    assert checked.record["run_folder"]["object_set"] == "Nuclei"


def _notes(source: Path, execution: dict, **chosen: str) -> tuple[str, ...]:
    """What the report says first of ``source``, its own record holding this ``execution``."""
    settings = {**SETTINGS, "entry": {**SETTINGS["entry"], **chosen}}
    record = {"identity": "0" * 64, "execution": execution}
    (source / ENTRY_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    opened = entry.open_input(source)
    return entry.prepare(opened, entry.resolve_settings(opened, settings)).notes


def test_the_images_that_failed_are_named_with_their_condition_and_repeat(tmp_path) -> None:
    source = feature_output(tmp_path)
    # DrugA's folder experiment_23 is the biological repeat Day1; "loose.tif" is in no known folder.
    images = ["DrugA/experiment_23/a.tif", "DrugA/experiment_23/b.tif", "loose.tif"]
    without = _notes(source, {"workers": 1})
    assert _notes(source, {"failed_images": []}) == without
    said = [note for note in _notes(source, {"failed_images": images}) if note not in without]
    assert said == [
        (
            "3 images failed when the features were measured, and what could not be measured is "
            "missing from this report: loose.tif; condition DrugA, biological repeat Day1: a.tif "
            "and b.tif. A failed image is left out completely: it is counted neither as an "
            "acquired field nor as an empty one. The feature output says why each one failed."
        )
    ]


def _with_fields(source: Path, fields: list[tuple[str, str, str, str]]) -> None:
    """Rename the first fields of the set in every table: condition folder kept, the rest given."""
    export = source / "coverage" / SET
    key = ["condition", "biological_repeat", "technical_repeat", "position_id"]
    fovs = pd.read_csv(export / "fovs.csv", dtype=str)
    new = {}
    for condition, *names in fields:
        rows = fovs[(fovs["condition"] == condition) & (fovs["biological_repeat"] == names[0])]
        old = next(row for row in rows[key].itertuples(index=False, name=None) if row not in new)
        new[old] = (condition, *names)
    for name in ("objects.csv", "fovs.csv", "tables/shape.csv"):
        table = pd.read_csv(export / name, dtype=str)
        rows = [new.get(row, row) for row in table[key].itertuples(index=False, name=None)]
        table[key] = pd.DataFrame(rows, columns=key, index=table.index)
        table.to_csv(export / name, index=False)
    write_manifest(source)


def test_only_a_failed_image_that_is_no_field_of_the_table_is_named(tmp_path) -> None:
    """An image that failed for the patches only is still a field of the objects: no note there,
    but the patch table lacks it. The same position name in another repeat is another field."""
    source = feature_output(tmp_path)
    fovs = pd.read_csv(source / "coverage" / SET / "fovs.csv", dtype=str)
    repeats = fovs.loc[fovs["condition"] == "DrugA", "biological_repeat"].unique()[:2]
    _with_fields(source, [("DrugA", repeats[0], "single", "f01")])
    without = _notes(source, {})
    held = f"DrugA/{repeats[0]}/f01.ome.tif"
    assert _notes(source, {"failed_images": [held]}) == without
    # The set of the patches lacks the field: read there, the same record names the image.
    patches = source / "coverage" / "Patches"
    shutil.copytree(source / "coverage" / SET, patches)
    for name in ("objects.csv", "fovs.csv", "tables/shape.csv"):
        table = pd.read_csv(patches / name, dtype=str)
        table[table["position_id"] != "f01"].to_csv(patches / name, index=False)
    write_manifest(source)
    (note,) = _notes(source, {"failed_images": [held]}, object_set="Patches")
    assert note.startswith("1 image failed") and "f01.ome.tif" in note
    shutil.rmtree(patches)
    write_manifest(source)
    others = [
        f"DrugA/{repeats[1]}/f01.ome.tif",  # the same name in another repeat
        f"DrugA/{repeats[0]}/D07/f01.ome.tif",  # and in another technical repeat
        "loose.tif",
        "a/b/c/d/f01.tif",  # deeper than the experiment's levels
        ".tif",
    ]
    (note,) = [n for n in _notes(source, {"failed_images": [held, *others]}) if n not in without]
    assert note.startswith("5 images failed") and note.count("f01") == 3


def test_the_page_and_both_texts_name_the_same_failed_images(tmp_path) -> None:
    source = feature_output(tmp_path)
    fovs = pd.read_csv(source / "coverage" / SET / "fovs.csv", dtype=str)
    first = fovs[fovs["condition"] == "DrugA"].iloc[0]
    _with_fields(source, [("DrugA", first["biological_repeat"], "single", "kept")])
    folder = f"DrugA/{first['biological_repeat']}"
    record = {
        "identity": "0" * 64,
        "execution": {"failed_images": [f"{folder}/kept.tif", f"{folder}/unreadable.tif"]},
    }
    (source / ENTRY_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    output = entry.run_folder(source, tmp_path / "out", settings=SETTINGS).output
    for name in ("report.html", "report_short.txt", "report_full.txt"):
        said = " ".join((output / name).read_text(encoding="utf-8").split())
        assert said.count("1 image failed when the features were measured") == 1, name
        assert "unreadable.tif" in said and "kept.tif" not in said, name


def test_beyond_ten_places_the_failed_images_are_counted_per_place() -> None:
    groups = {f"Day{i:02}": {"DMSO": f"plate{i:02}"} for i in range(11)}
    block = SimpleNamespace(conditions={"DMSO": "DMSO"}, repeat_groups=groups)
    images = [f"DMSO/plate{i:02}/a.tif" for i in range(11)]
    (note,) = failed_note(images, block)
    assert "condition DMSO, biological repeat Day00: 1 image;" in note and "a.tif" not in note
    (listed,) = failed_note(images[:10], block)
    assert "condition DMSO, biological repeat Day00: a.tif;" in listed


# --- the page of a feature output: no notes, unchanged (#673) --------------------------------


class _FixedClock(datetime.datetime):
    """``datetime`` whose ``now`` is one fixed moment: the answers' and the page's time stamps."""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 6, tzinfo=tz)


def test_a_feature_outputs_page_is_html_report_without_notes(tmp_path, monkeypatch) -> None:
    """The entry gives the page its notes (Spec ADR 0007 T5, T7) from the text reports' source;
    a feature output has none, so its page is ``html_report``'s on the same report, byte for
    byte, with no "About the input" card (the time stamps fixed, as the route test fixes them).
    What the entry adds: preprocessing's findings did not come (``_before_compare``)."""
    from morphocoverage.workflows import _html_page, guided
    from morphocoverage.workflows._before_compare import NOT_PASSED_ON, with_findings
    from morphocoverage.workflows.html_report import html_report
    from morphocoverage.workflows.retrospective import report

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    monkeypatch.setattr(guided, "datetime", _FixedClock)
    monkeypatch.setattr(_html_page, "datetime", _FixedClock)
    source = entry.open_input(feature_output(tmp_path))
    output = entry.run_folder(source.path, settings=SETTINGS).output
    prepared = entry.prepare(source, entry.resolve_settings(source, SETTINGS))
    assert prepared.notes == ()
    scan = prepared.scan
    result = report(scan.objects, scan.fovs, prepared.setup, integrity=True)
    result = with_findings(result, NOT_PASSED_ON)
    attach = [output / SCAN_FILE, output / ANSWERS_FILE]
    page = html_report(result, scan.objects, scan.fovs, tmp_path / "python", attach=attach)
    written = (output / "report.html").read_bytes()
    assert written == page.read_bytes()
    assert b'id="input-notes"' not in written
