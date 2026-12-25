"""The guided session: load, scan, ask, save the answers, continue or start over, report
(workflows.guided)."""

import json
import os
import time
import warnings
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from _helpers_embedding import EMPTY, NOTHING_UNDER
from _helpers_feature_tables import _tables
from _helpers_guided import Script, _cells
from _helpers_guided import Script as GuidedScript
from _helpers_guided import _cells as guided_cells

from morphocoverage.provenance import table_checksum
from morphocoverage.workflows import Answers, guide, load_answers, save_answers, scan_design
from morphocoverage.workflows._guided_ask import _selection, ask_scales
from morphocoverage.workflows._guided_tables import changed, entries
from morphocoverage.workflows._setup_parts import NoveltyDimensionWarning
from morphocoverage.workflows.guided import ANSWERS_FILE, rough_runtime


def _run(objects, folder, answers, **kwargs):
    script = Script(answers)
    result = guide(objects, folder=folder, ask=script.ask, say=script.say, **kwargs)
    return result, script


def test_the_questions_are_asked_and_the_answers_saved(tmp_path):
    # loaded? unit (default), one control? control (default: siCTRL), positive control,
    # aim, features, readout, tolerance
    result, script = _run(
        _cells(),
        tmp_path,
        ["y", "", "", "", "siA#1", "both", "1,3", "area", "15%"],
        run_report=False,
    )
    answers = result.answers
    assert answers.control == {"condition": "siCTRL"}
    assert answers.positive == {"condition": "siA#1"}
    assert result.setup.positive.selector == {"condition": "siA#1"}
    assert answers.aim == "both"
    assert answers.features == ["area", "aspect"]
    assert answers.readout == "area"
    assert answers.observation_unit == "cell"
    assert answers.fingerprint_tolerance == pytest.approx(0.15)
    saved = json.loads((tmp_path / ANSWERS_FILE).read_text())
    assert saved["dataset"]["checksum"] == table_checksum(_cells())
    assert load_answers(tmp_path) == answers
    assert (tmp_path / "scan.txt").exists()
    # The guided session prints the scan without its API questions, then asks them itself.
    assert "Before the analysis" not in script.text
    assert "Design scan" in script.text
    setup = result.setup
    assert setup.readout == "area" and setup.features == ("area", "aspect")
    assert setup.fingerprint[0].threshold == pytest.approx(0.15)
    assert setup.novelty is not None


def test_saved_answers_are_continued_or_deleted(tmp_path):
    _run(_cells(), tmp_path, ["y", "", "", "", "", "", "all", ""], run_report=False)
    result, script = _run(_cells(), tmp_path, [""], run_report=False)
    assert "were found for this table" in script.text
    assert result.answers.aim == "population" and result.setup.fingerprint == ()
    # Start over: the file is deleted and every question is asked again.
    result, script = _run(
        _cells(), tmp_path, ["start over", "y", "", "", "4", "", "intensity"], run_report=False
    )
    assert "The saved answers were deleted" in script.text
    assert result.answers.control is None and result.answers.features == ["intensity"]
    assert load_answers(tmp_path).features == ["intensity"]


def test_enter_keeps_an_answers_file_that_cannot_be_reused(tmp_path):
    # The deletion prompt defaults to no: only an explicit "y" deletes the file.
    _run(_cells(), tmp_path, ["y", "", "", "", "", "", "all", ""], run_report=False)
    before = (tmp_path / ANSWERS_FILE).read_bytes()
    result, script = _run(_cells(seed=1), tmp_path, [""], run_report=False)
    assert script.prompts == ["Delete them and start over? [y/N] "]
    assert result.stopped.endswith("choose another folder for this table")
    assert (tmp_path / ANSWERS_FILE).read_bytes() == before
    (tmp_path / ANSWERS_FILE).write_text("{not json")
    result, script = _run(_cells(), tmp_path, [""], run_report=False)
    assert result.stopped.endswith("choose another folder for this table")
    assert (tmp_path / ANSWERS_FILE).read_text() == "{not json"


def test_answers_for_another_table_are_never_reused(tmp_path):
    _run(_cells(), tmp_path, ["y", "", "", "", "", "", "all", ""], run_report=False)
    other = _cells(seed=1)
    result, script = _run(other, tmp_path, ["n"], run_report=False)
    assert "cannot be reused for this one" in script.text
    assert result.stopped.endswith("choose another folder for this table")
    assert (tmp_path / ANSWERS_FILE).exists()
    _run(other, tmp_path, ["y", "y", "", "", "", "", "", "1"], run_report=False)
    assert load_answers(tmp_path).dataset["checksum"] == table_checksum(other)


def test_a_dataset_that_did_not_load_stops_without_saving(tmp_path):
    result, script = _run(_cells(), tmp_path, ["n"], run_report=False)
    assert result.answers is None and result.stopped
    assert "Fix the tables" in script.text
    assert not (tmp_path / ANSWERS_FILE).exists()


def test_paths_and_the_folder_are_asked_and_bad_answers_asked_again(tmp_path):
    path = tmp_path / "cells.csv"
    _cells().to_csv(path, index=False)
    folder = tmp_path / "results"
    script = Script(
        [
            str(path),
            "",
            "",  # no other feature tables (owner, 2026-10-05)
            str(folder),
            "maybe",
            "y",
            "",
            "",
            "9",
            "",
            "",
            "2",
            "0",
            "1-2",
            "",
            "200",
            "0.2",
        ]
    )
    result = guide(ask=script.ask, say=script.say, run_report=False)
    assert result.folder == folder
    assert result.answers.dataset["objects"] == str(path)
    assert result.answers.features == ["area", "intensity"]
    assert result.answers.fingerprint_tolerance == pytest.approx(0.2)
    assert script.text.count("Please answer again.") == 4


def test_selections():
    options = ["a", "b", "c", "d"]
    assert _selection("all", options) == options
    assert _selection("4, 1-2", options) == ["a", "b", "d"]
    assert _selection("C,a", options) == ["a", "c"]
    assert "outside" in _selection("2-9", options)
    assert "not one of the options" in _selection("e", options)


def test_answers_are_checked():
    with pytest.raises(ValueError, match="readout"):
        Answers(True, None, "population", ["area"], "intensity", "cell")
    with pytest.raises(ValueError, match="fingerprint_tolerance"):
        Answers(True, None, "fingerprint", ["area"], "area", "cell")
    with pytest.raises(ValueError, match="aim must be"):
        Answers(True, None, "rare", ["area"], "area", "cell")


def test_an_unreadable_answers_file_is_offered_for_deletion(tmp_path):
    (tmp_path / ANSWERS_FILE).write_text("{not json")
    with pytest.raises(ValueError, match="not a saved-answers file"):
        load_answers(tmp_path)
    _, script = _run(_cells(), tmp_path, ["y", "y", "", "", "", "", "", "1"], run_report=False)
    assert "cannot be read" in script.text
    assert load_answers(tmp_path).features == ["area"]


def test_the_session_ends_with_the_report_saved(tmp_path):
    # A figure of an earlier session in this folder is not this report's.
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "stale.png").write_bytes(b"png")
    os.utime(tmp_path / "figures" / "stale.png", (time.time() - 3600,) * 2)
    result, script = _run(_cells(), tmp_path, ["y", "", "", "", "", "", "all", "", ""])
    with zipfile.ZipFile(tmp_path / f"{tmp_path.name}.zip") as archive:
        names = archive.namelist()
    assert f"{tmp_path.name}/figures/area.png" in names
    assert f"{tmp_path.name}/figures/stale.png" not in names
    for name in ("scan.txt", "report_short.txt", "report_full.txt", ANSWERS_FILE):
        assert (tmp_path / name).exists()
    # The page, with the readout and the best-ranked features, then the PCA and UMAP of all
    # three, raw and normalised, each as PNG and PDF.
    assert "report.html, one file to open with a double click" in script.text
    assert (tmp_path / f"{tmp_path.name}.zip").exists()
    page = (tmp_path / "report.html").read_text()
    assert "All 3 features at once" in page and "embedding-data" in page
    for name in ("area", "pca_raw", "umap_raw", "pca_normalised", "umap_normalised"):
        for kind in ("png", "pdf"):
            assert (tmp_path / "figures" / f"{name}.{kind}").exists()
    assert result.report.discovery.top()[0] == "area"
    assert "Microscopist's report" in (tmp_path / "report_short.txt").read_text()
    assert result.report is not None
    save_answers(tmp_path, result.answers)
    assert load_answers(tmp_path).readout == "area"


POPULATION = ["y", "", "", "", "", "", "all", ""]  # loaded, unit, one control?, ...


def _fields(objects):
    """The FOV table of ``objects``: one row per field with its condition and repeat."""
    columns = ["image_file", "condition", "biological_repeat"]
    return objects[columns].drop_duplicates().reset_index(drop=True)


def _guided(objects, fovs, folder, answers):
    script = Script(answers)
    result = guide(objects, fovs, folder=folder, ask=script.ask, say=script.say, run_report=False)
    return result, script


def test_357_saved_answers_need_the_same_fov_table_too(tmp_path):
    cells = _cells()
    fovs = _fields(cells)
    _guided(cells, fovs, tmp_path, POPULATION)
    saved = json.loads((tmp_path / ANSWERS_FILE).read_text())
    assert saved["version"] == 3 and saved["dataset"]["fovs_checksum"] == table_checksum(fovs)
    _, script = _guided(cells, fovs.copy(), tmp_path, [""])
    assert "were found for this table" in script.text
    moved = fovs.copy()
    moved.loc[0, "biological_repeat"] = "2026_02_01"
    empty = pd.concat([fovs, fovs.iloc[[0]].assign(image_file="empty.tif")], ignore_index=True)
    for other in (moved, empty, None):
        result, script = _guided(cells, other, tmp_path, ["n"])
        assert "cannot be reused for this one" in script.text
        assert result.stopped.endswith("choose another folder for this table")


def test_357_answers_saved_without_a_fov_table_are_not_reused_with_one(tmp_path):
    cells = _cells()
    _guided(cells, None, tmp_path, POPULATION)
    assert load_answers(tmp_path).dataset["fovs_checksum"] is None
    result, script = _guided(cells, _fields(cells), tmp_path, ["n"])
    assert "cannot be reused for this one" in script.text and result.stopped


def test_357_the_same_tables_under_other_paths_are_the_same_dataset(tmp_path):
    cells = _cells()
    paths = []
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir()
        cells.to_csv(folder / "cells.csv", index=False)
        _fields(cells).to_csv(folder / "fovs.csv", index=False)
        paths.append((folder / "cells.csv", folder / "fovs.csv"))
    results = tmp_path / "results"
    # Given as paths, the session asks for other feature tables first: none here.
    _guided(*paths[0], results, ["", *POPULATION])
    result, script = _guided(*paths[1], results, ["", ""])
    assert "were found for this table" in script.text and result.answers is not None


def test_answers_of_another_version_are_not_read_and_are_offered_for_deletion(tmp_path):
    cells = _cells()
    _guided(cells, None, tmp_path, POPULATION)
    path = tmp_path / ANSWERS_FILE
    old = json.loads(path.read_text())
    old["version"] = 1
    del old["dataset"]["fovs_checksum"]
    path.write_text(json.dumps(old))
    result, script = _guided(cells, None, tmp_path, ["y", *POPULATION])
    assert "was not written by this version of the guided session" in script.text
    assert "saved by an earlier version" not in script.text
    assert result.answers is not None and load_answers(tmp_path).version == 3
    _, script = _guided(cells, None, tmp_path, [""])
    assert "were found for this table" in script.text


# --- Other feature tables (owner, 2026-10-05) --------------------------------------------


def _embedding(cells, drop=0, seed=3):
    key = cells[["condition", "biological_repeat", "image_file", "label_id"]]
    rng = np.random.default_rng(seed)
    return key.assign(**{f"dino_{j}": rng.normal(size=len(key)) for j in range(4)}).iloc[drop:]


def test_other_feature_tables_are_asked_for_checked_named_and_saved(tmp_path):
    cells = _cells()
    path, good, short = tmp_path / "cells.csv", tmp_path / "dino.csv", tmp_path / "short.csv"
    cells.to_csv(path, index=False)
    _embedding(cells).to_csv(good, index=False)
    _embedding(cells, drop=2).to_csv(short, index=False)
    # Each table's tag asked after its name, "no" (non-explainable) by default (2026-10-06).
    tables = [
        *("y", str(tmp_path / "missing.csv"), str(short), "short", ""),
        *(str(good), "DINOv2", "", ""),
    ]
    questions = ["y", "", "", "", "", "", "all", ""]
    result, script = _run(str(path), tmp_path / "results", tables + questions, run_report=False)
    assert "other feature tables for the same observations" in script.prompts[0]
    assert "It cannot be read" in script.text
    assert "'short' lacks a row for 2 observations" in script.text
    assert "DINOv2: 4 feature columns, non-explainable, checked." in script.text
    entry = result.answers.dataset["feature_tables"]
    # The checksum of the rows sorted by their identity (owner, 2026-10-06).
    checksum = entry[0]["checksum"]
    assert entry == [
        {"name": "DINOv2", "path": str(good), "tag": "non-explainable", "checksum": checksum}
    ]
    tables = {"DINOv2": (pd.read_csv(good), None, "non-explainable")}
    assert checksum == entries(tables, cells)[0]["checksum"]
    assert result.setup.feature_tables == {"DINOv2": tuple(f"dino_{j}" for j in range(4))}
    # Listed in the scan, which is printed before "Did your dataset load correctly?".
    scan = (tmp_path / "results" / "scan.txt").read_text()
    line = "Other feature table DINOv2 (non-explainable): 4 feature columns, every observation"
    assert line in scan
    assert script.text.index("Other feature table DINOv2") < script.text.index("Loaded correctly?")
    assert "Other feature tables: DINOv2" in "\n".join(result.answers.lines())


def test_saved_answers_are_reused_only_with_the_same_other_tables(tmp_path):
    cells = _cells()
    first = {"DINOv2": _embedding(cells)}
    _run(
        cells,
        tmp_path,
        ["y", "", "", "", "", "", "all", ""],
        run_report=False,
        feature_tables=first,
    )
    result, script = _run(cells, tmp_path, [""], run_report=False, feature_tables=first)
    assert "were found for this table" in script.text and result.setup.feature_tables
    other = {"DINOv2": _embedding(cells, seed=4)}
    result, script = _run(cells, tmp_path, ["n"], run_report=False, feature_tables=other)
    assert "cannot be reused for this one" in script.text and result.answers is None
    # The refusal names the table that changed (owner, 2026-10-06).
    assert "what differs: the feature table 'DINOv2'." in " ".join(script.text.split())


def test_saved_answers_are_reused_for_a_table_in_another_row_order(tmp_path):
    cells = _cells()
    first = {"DINOv2": _embedding(cells)}
    _run(
        cells,
        tmp_path,
        ["y", "", "", "", "", "", "all", ""],
        run_report=False,
        feature_tables=first,
    )
    shuffled = {"DINOv2": first["DINOv2"].sample(frac=1, random_state=0)}
    result, script = _run(cells, tmp_path, [""], run_report=False, feature_tables=shuffled)
    assert "were found for this table" in script.text and result.setup.feature_tables


MANY = "With 8 features, small groups of unusual cells are often missed; choose fewer features."


def _eight_features():
    """The guided cells with 8 features, enough for small states to be missed."""
    objects = _cells()[["image_file", "condition", "biological_repeat"]]
    values = np.random.default_rng(0).normal(5, 1, size=(len(objects), 8))
    return objects.assign(**{f"f{i}": values[:, i] for i in range(8)})


def test_many_features_are_said_once_in_the_session_s_own_words(tmp_path):
    """The session silenced the warning; then it was printed twice, with a file name and advice
    on a Setup that the session never asks for (#658)."""
    answers = ["y", "", "", "", "", "both", "all", "", "", ""]
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        result, script = _run(_eight_features(), tmp_path, answers, n_jobs=1)
    assert result.report is not None and result.setup.novelty is not None
    assert script.said.count(f"Note: {MANY}") == 1
    assert [w for w in given if issubclass(w.category, NoveltyDimensionWarning)] == []


def test_the_answers_setup_warns_in_the_same_words():
    """As the entry makes its Setup, from settings that take no transform either."""
    objects = _eight_features()
    many = [f"f{i}" for i in range(8)]
    answers = Answers(
        loaded_correctly=True,
        control=None,
        aim="fingerprint",
        features=many,
        readout="f0",
        observation_unit="cell",
        fingerprint_tolerance=0.2,
    )
    with pytest.warns(NoveltyDimensionWarning) as given:
        answers.setup(scan_design(objects, feature_cols=many))
    assert [str(w.message) for w in given] == [MANY]


def test_a_fingerprint_with_other_tables_has_one_criterion_per_table():
    answers = Answers(
        loaded_correctly=True,
        control=None,
        aim="fingerprint",
        features=["area", "aspect"],
        readout="area",
        observation_unit="cell",
        fingerprint_tolerance=0.2,
    )
    # Owner, 2026-10-06: the explainable features and each table apart, each its verdict.
    explainable, dino = answers.fingerprint({"DINOv2": tuple(f"d{i}" for i in range(8))})
    assert explainable.metric.features == ("area", "aspect")
    assert dino.metric.features == tuple(f"d{i}" for i in range(8))
    assert dino.metric.weights is None and dino.threshold == explainable.threshold == 0.2
    assert dino.description == "the covariance of the standardised DINOv2 columns within 20%"
    assert answers.fingerprint() == (explainable,)


def test_b14_saved_answers_with_nothing_under_the_controls_are_refused_on_reload(tmp_path):
    answers = Answers(True, {"condition": "cA"}, "population", ["area"], "area", "cell")
    path = save_answers(tmp_path, answers)
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "control": EMPTY}))
    with pytest.raises(ValueError, match=NOTHING_UNDER):
        load_answers(tmp_path)


def test_the_declared_fingerprint_runs_per_table():
    answers = Answers(
        loaded_correctly=True,
        control={"condition": "ctrl"},
        aim="fingerprint",
        features=["area", "shape"],
        readout="area",
        observation_unit="cell",
        fingerprint_tolerance=0.2,
    )
    criteria = answers.fingerprint({"DINO": ("e0", "e1"), "DINOv3": ("v0", "v1")})
    assert [c.metric.features for c in criteria] == [
        ("area", "shape"),
        ("e0", "e1"),
        ("v0", "v1"),
    ]
    assert {c.threshold for c in criteria} == {0.2} and all(
        c.metric.weights is None for c in criteria
    )


def test_a_reordered_table_keeps_its_checksum_and_a_changed_one_is_named():
    objects, _, embedding = _tables()
    first = entries({"DINO": (embedding, None, "non-explainable")}, objects)
    shuffled = entries(
        {"DINO": (embedding.sample(frac=1, random_state=0), None, "non-explainable")}, objects
    )
    assert first == shuffled
    edited = embedding.assign(e0=embedding["e0"] + 1e-3)
    later = entries({"DINO": (edited, None, "non-explainable")}, objects)
    saved = {"checksum": "a", "fovs_checksum": None, "feature_tables": first}
    now = {"checksum": "a", "fovs_checksum": None, "feature_tables": later}
    assert changed(saved, now) == ["the feature table 'DINO'"]
    assert changed(saved, {**now, "feature_tables": []}) == [
        "the feature table 'DINO', not given this time"
    ]


def test_the_rough_runtime_counts_the_other_tables():
    alone = rough_runtime(17, 3)
    assert rough_runtime(17, 3, tables=(400,)) > alone
    assert rough_runtime(17, 3, tables=(1500,)) > rough_runtime(17, 3, tables=(400,))
    assert rough_runtime(17, 3, tables=()) == alone


def test_the_guided_session_proposes_ratios_for_intensities_and_areas_and_saves_them(tmp_path):
    objects = pd.DataFrame(
        {"area": [1.0, 2.0], "Mean intensity": [3.0, 4.0], "shift": [-1.0, 2.0], "len": [1, 2]}
    )
    said = []
    yes = ask_scales(lambda _: "", said.append, objects, ["area", "Mean intensity", "shift"])
    assert yes == {"area": "ratio", "Mean intensity": "ratio"}  # shift can be negative
    no = ask_scales(lambda _: "n", said.append, objects, ["area", "len"])
    assert no == {"area": "difference"}
    assert ask_scales(lambda _: "", said.append, objects, ["len"]) == {}
    script = GuidedScript(["y", "", "", "", "", "", "1,3", "area"], scales=False)
    script.answers.insert(8, "n")  # the scale question, after the readout
    result = guide(
        guided_cells(), folder=tmp_path, ask=script.ask, say=script.say, run_report=False
    )
    assert any(p.startswith("Test the changes of area") for p in script.prompts)
    assert result.answers.scales == {"area": "difference"}
    assert result.setup.scales == {"area": "difference"}
    assert load_answers(tmp_path).scales == {"area": "difference"}
    assert "Tested as differences to the control: area." in result.answers.lines()


def test_answers_name_several_controls_with_parents_and_master():
    answers = Answers(
        loaded_correctly=True,
        control={"condition": {"A": ["a", "b"], "B": {"t": "c"}, "C": []}},
        aim="population",
        features=["area", "dna."],
        readout="area",
        observation_unit="cell",
        control_parents={"A": "C", "B": ["C", "t"]},
        master_control="A",
    )
    assert answers.lines() == [
        "Control: A for a, b; B for c; C for -; A under C; B under C; master A.",
        "Aim: compare the population averages of the conditions (the readout's mean).",
        "Features (2): area, dna.",
        "Readout: area.",
        "One row is a cell.",
    ]


def test_answers_name_every_optional_answer():
    answers = Answers(
        loaded_correctly=True,
        control={"condition": {"A": ["a"]}},
        aim="population",
        features=["area", "dna."],
        readout="area",
        observation_unit="cell",
        positive={"condition": "YAP"},
        rare_label="m",
        fingerprint_tolerance=0.1,
        experiment={"a": "e1", "A": "e2"},
        scales={"area": "log"},
        dataset={
            "feature_tables": [
                {"name": "D", "path": None},
                {"name": "E", "path": "x.csv", "tag": "explainable"},
            ]
        },
    )
    assert answers.lines() == [
        "Control: A for a.",
        "Aim: compare the population averages of the conditions (the readout's mean).",
        "Features (2): area, dna.",
        "Readout: area.",
        "One row is a cell.",
        "Other feature tables: D (non-explainable, a DataFrame), E (explainable, x.csv).",
        "Positive control: YAP.",
        "Phenotype column: m (its share as the rare target, seen in 3 fields with 95% chance).",
        "Fingerprint tolerance: 10%.",
        "Experiments, each corrected on its own: e1 and e2.",
    ]


def test_a_report_on_a_rebuilt_fov_table_says_its_empty_fields_are_unknown(tmp_path):
    """Guards against the guided report reading the FOV table the scan rebuilt from the
    observations as the acquisition's: its empty fields are unknown (``pd.NA``), never 0, and
    the settings and the text say the table was rebuilt; with a FOV table given they are
    counted."""
    from morphocoverage.retrospective.overview import ACQUIRED_FIELDS, OBSERVED_FIELDS
    from morphocoverage.workflows._report_steps import REBUILT_LIMIT

    cells = _cells()
    rebuilt, _ = _run(cells, tmp_path / "rebuilt", ["y", "", "", "", "", "", "all", "", ""])
    assert rebuilt.scan.settings["fovs_given"] is False
    overview = rebuilt.report.results["overview"]
    assert overview.counts["empty_fields"] is pd.NA
    assert overview.settings["acquisition_scope"] == OBSERVED_FIELDS
    assert rebuilt.report.settings["fovs_from_observations"] is True
    full = (tmp_path / "rebuilt" / "report_full.txt").read_text()
    assert REBUILT_LIMIT.split(",")[0] in " ".join(full.split())
    fovs = _fields(cells)
    given, _ = _guided_report(cells, fovs, tmp_path / "given")
    assert given.report.settings["fovs_from_observations"] is False
    assert given.report.results["overview"].settings["acquisition_scope"] == ACQUIRED_FIELDS
    assert given.report.results["overview"].counts["empty_fields"] == 0


def _guided_report(objects, fovs, folder):
    script = Script(["y", "", "", "", "", "", "all", "", ""])
    result = guide(objects, fovs, folder=folder, ask=script.ask, say=script.say)
    return result, script


def test_357_saved_labels_keep_their_type(tmp_path):
    # A condition 1 came back as "1", and a date as its text: no such condition in the table.
    day = pd.Timestamp("2024-01-05")
    answers = Answers(
        True,
        {"condition": np.int64(1)},
        "population",
        ["area"],
        "area",
        "cell",
        positive={"condition": day},
        experiment={1: "first", 2: "second"},
    )
    save_answers(tmp_path, answers)
    loaded = load_answers(tmp_path)
    assert loaded.control == {"condition": 1} and loaded.positive == {"condition": day}
    assert loaded.experiment == {1: "first", 2: "second"}
    with pytest.raises(TypeError, match="write that column as text"):
        save_answers(tmp_path, replace(answers, positive={"condition": object()}))


def test_positions_are_named_but_not_listed_among_the_features(tmp_path):
    cells = _cells()
    where = {"DNA__Nuclei__center_mass_x": cells["area"] * 1.5, "center_y": cells["area"] / 3}
    cells = cells.assign(**where)
    enter = ["y", "", "", "", "", "", "", ""]
    result, script = _run(cells, tmp_path / "enter", enter, run_report=False)
    assert (
        "2 columns are not listed, as they say which object it is or where it lies" in script.text
    )
    assert "DNA__Nuclei__center_mass_x and center_y. To assess one, type its name." in script.text
    chosen = result.answers.features
    assert not set(where) & set(chosen) and "area" in chosen
    assert result.setup.unnamed_features == tuple(chosen)  # still taken whole
    every, _ = _run(cells, tmp_path / "all", [*enter[:6], "all", ""], run_report=False)
    assert every.answers.features == chosen
    named = [*enter[:6], "area, center_y", ""]
    result, _ = _run(cells, tmp_path / "named", named, run_report=False)
    assert result.answers.features == ["area", "center_y"]
    assert result.setup.unnamed_features == ()


def test_enter_leaves_a_phenotype_column_out_of_the_features(tmp_path):
    # Enter took every numeric column, the 0/1 label among them, so the phenotype described
    # itself and could no longer be chosen as the phenotype (#549).
    cells = _cells()
    script = ["y", "", "", "", "", "", "", "", "mitotic"]
    cells["mitotic"] = np.arange(len(cells)) % 5 == 0
    cells["mitotic"] = cells["mitotic"].astype(int)
    result, _ = _run(cells, tmp_path, script, run_report=False)
    assert "mitotic" not in result.answers.features and "area" in result.answers.features
    assert result.answers.rare_label == "mitotic"
