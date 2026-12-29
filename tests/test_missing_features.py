"""Features with many missing values in the analyses that read every feature at once: left out
and named above 1% of the observations, which stay (owner, 2026-12-22)."""

import copy
import pickle
import warnings
from dataclasses import replace

import numpy as np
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
from _helpers_feature_tables import _cells, _table

from morphocoverage import normalize
from morphocoverage._wording import percent_fine
from morphocoverage.workflows import (
    Setup,
    default_novelty,
    entry,
    live_session,
    notebook_steps,
    report,
    scan_design,
)
from morphocoverage.workflows._contrasts import not_divided
from morphocoverage.workflows._feature_space import attached
from morphocoverage.workflows._html_maps import _tables, embeddings
from morphocoverage.workflows._missing_features import (
    MAX_MISSING,
    missing_notes,
    read_together,
    with_left_out,
)
from morphocoverage.workflows.figures import embedding_plots, plots
from morphocoverage.workflows.guided import Answers
from morphocoverage.workflows.html_report import html_report

FEATURES = ("area", "shape", "length", "texture")
CONTROL = {"condition": "ctrl"}
CELLS = 600  # 1% is 6 cells


def _data(missing: int = 30, where: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """600 cells of 2 conditions in 3 repeats with 4 features; ``texture`` has no value for
    the ``missing`` smallest cells (of condition ``where``, when given)."""
    objects, fovs, rng = _cells(fields=4, cells=25, conditions=("ctrl", "drug"))
    assert len(objects) == CELLS
    for name in FEATURES:
        objects[name] = rng.normal(10, 1, size=len(objects))
    pool = objects if where is None else objects[objects["condition"] == where]
    objects.loc[pool["area"].nsmallest(missing).index, "texture"] = np.nan
    return objects, fovs


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _scanned(objects: pd.DataFrame, fovs: pd.DataFrame, **fields) -> Setup:
    """The Setup of a scan whose features were taken whole, none named."""
    scan = _quiet(scan_design, objects, fovs, control=CONTROL, observation_unit="cell")
    return _quiet(scan.setup, "area", **fields)


def _said(result) -> str:
    return " ".join(result.summary(detail="full").split())


def test_a_feature_often_missing_is_left_out_and_every_cell_stays():
    objects, fovs = _data(30)
    result = _quiet(report, objects, fovs, _scanned(objects, fovs))
    assert result.setup.left_out_features == {"texture": 0.05}
    populations = result.results["populations"].populations.settings
    assert populations["observations"] == CELLS and populations["incomplete_observations"] == 0
    assert "texture" not in populations["features"]
    space = result.results["separation"].spaces.iloc[0]
    assert (space["features"], space["left_out"]) == (3, 0)
    assert "the 3 explainable features" in result.results["unusual"].settings["space"]
    said = _said(result)
    assert "1 feature left out of the analyses that read every feature at once" in said
    assert "texture (5.0%)" in said and "with a missing value of" not in said
    assert "(shape and length) are used for the unusual cells" in said
    # Tested feature by feature as before, on its own values.
    assert "texture" in set(result.discovery.tests["feature"])


@pytest.mark.parametrize(("missing", "left"), [(6, False), (7, True)])
def test_exactly_one_percent_keeps_the_feature(missing, left):
    objects, fovs = _data(missing)
    assert missing / CELLS == MAX_MISSING or left
    setup = with_left_out(objects, _scanned(objects, fovs))
    assert ("texture" not in read_together(setup).columns) is left


def test_below_the_share_the_cells_are_left_out_and_counted_by_condition():
    # Under 1% of all cells, all of them in one condition: the counts show it.
    objects, fovs = _data(6, where="drug")
    result = _quiet(report, objects, fovs, _scanned(objects, fovs))
    assert result.setup.left_out_features is None
    assert result.results["populations"].populations.settings["incomplete_observations"] == 6
    assert (
        "6 cells with a missing value of the explainable features left out of these analyses: "
        "drug 6 of 300 (2%); none in the others." in _said(result)
    )


def test_a_named_feature_is_kept_and_its_cost_is_said():
    objects, fovs = _data(30)
    setup = Setup(readout="area", features=FEATURES, control=CONTROL, observation_unit="cell")
    result = _quiet(report, objects, fovs, setup)
    assert result.setup.left_out_features is None
    settings = result.results["populations"].populations.settings
    assert "texture" in settings["features"] and settings["incomplete_observations"] == 30
    said = _said(result)
    assert "your settings name them" in said and "have no value: texture (5.0%)" in said
    assert "30 cells of 600 (5%)" in said


def test_naming_the_features_of_a_scan_names_them():
    objects, fovs = _data(30)
    assert _scanned(objects, fovs).unnamed_features == FEATURES
    assert _scanned(objects, fovs, features=FEATURES).unnamed_features == ()
    named = _quiet(scan_design, objects, fovs, feature_cols=list(FEATURES), control=CONTROL)
    assert named.setup("area").unnamed_features == ()


def test_every_feature_taken_in_the_guided_session_is_not_a_named_one():
    objects, fovs = _data(30)
    scan = _quiet(scan_design, objects, fovs, control=CONTROL, observation_unit="cell")
    told = {"loaded_correctly": True, "control": CONTROL, "aim": "population"}
    told |= {"readout": "area", "observation_unit": "cell", "dataset": {}}
    told |= {"fingerprint_tolerance": None, "positive": None}
    every = Answers(features=list(FEATURES), **told)
    some = Answers(features=["area", "texture"], **told)
    assert every.setup(scan).unnamed_features == FEATURES
    assert some.setup(scan).unnamed_features == ()


def test_the_settings_of_the_entry_name_their_features(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)
    source = entry.open_input(feature_output(tmp_path))
    prepared = entry.prepare(source, entry.resolve_settings(source, SETTINGS))
    assert prepared.setup.features and prepared.setup.unnamed_features == ()


@pytest.fixture(scope="module")
def output_with_missing(tmp_path_factory):
    """A feature output whose feature ``texture`` has no value for about 30% of DrugA's cells
    and 12% of the control's, about 20% in all, and its report with ``features = "all"``."""
    source = feature_output(tmp_path_factory.mktemp("missing"))
    export = source / "coverage" / SET
    shape = pd.read_csv(export / "tables" / "shape.csv")
    rng = np.random.default_rng(3)
    shape["texture"], shape["length"] = rng.normal(10, 1, size=(2, len(shape)))
    for label, share in (("CTRL", 0.12), ("DrugA", 0.30)):
        rows = shape.index[shape["condition"] == label]
        lost = rng.choice(rows, round(share * len(rows)), replace=False)
        shape.loc[lost, "texture"] = np.nan
    shape.to_csv(export / "tables" / "shape.csv", index=False)
    record = coverage_record(source)
    record["tables"]["shape"]["units"] |= {"texture": "1", "length": "1"}
    write_record(export, record)
    write_manifest(source)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(entry, "brick_identity", certain_identity)
        yield source, _quiet(entry.run_folder, source, settings=_naming("all")), shape


def _naming(features) -> dict:
    return {"entry": {**SETTINGS["entry"], "features": features}}


def test_all_the_features_of_an_output_keep_every_cell(output_with_missing):
    _, result, shape = output_with_missing
    lost = shape["texture"].isna().groupby(shape["condition"]).mean()
    assert lost["DrugA"] > 0.25 and lost["CTRL"] < 0.15
    left = f"texture ({percent_fine(shape['texture'].isna().mean())})"
    text = (result.output / "report_full.txt").read_text(encoding="utf-8")
    said = " ".join(text.split())
    assert "1 feature left out of the analyses that read every feature at once" in said
    assert f"observations, the whole-table tests): {left}. This is the share" in said
    assert "with a missing value of" not in said and "your settings name them" not in said
    page = (result.output / "report.html").read_text(encoding="utf-8")
    assert left in page
    tested = (result.output / "figures" / "tests_cell_level.csv").read_text(encoding="utf-8")
    assert "texture" in tested  # its own test stays


def test_a_typed_list_of_every_feature_is_all_and_a_shorter_one_names_them(output_with_missing):
    source, result, _ = output_with_missing
    typed = ["Cells__area", "x", "texture", "length"]
    again = _quiet(entry.run_folder, source, settings=_naming(typed))
    assert again.reused and again.record["identity"] == result.record["identity"]
    opened = entry.open_input(source)

    def setup(features):
        prepared = entry.prepare(opened, entry.resolve_settings(opened, _naming(features)))
        return with_left_out(prepared.scan.objects, prepared.setup)

    assert setup("all") == setup(typed)
    assert list(setup(typed).left_out_features) == ["texture"]
    assert setup(["x", "texture"]).left_out_features is None  # named one by one


def test_the_readout_is_never_left_out():
    objects, fovs = _data(0)
    objects.loc[:29, "area"] = np.nan
    setup = with_left_out(objects, _scanned(objects, fovs))
    assert "area" in setup.unnamed_features and setup.left_out_features is None


def _with_table(missing: int, every: bool = False):
    objects, fovs = _data(0)
    rng = np.random.default_rng(1)
    table = _table(objects, rng.normal(size=(len(objects), 5)), "d")
    if every:  # each column for other cells, so every cell is measured
        for j in range(5):
            table.loc[j * missing : (j + 1) * missing - 1, f"d{j}"] = np.nan
    else:
        table.loc[: missing - 1, "d4"] = np.nan
    return objects, fovs, {"DINO": table}


def _attached(objects, fovs, tables) -> tuple[Setup, list[str]]:
    """The Setup with ``tables`` attached, and the notes on what is missing."""
    setup = Setup(readout="area", features=FEATURES, control=CONTROL, observation_unit="cell")
    merged, setup, _ = attached(objects, fovs, setup, tables)
    return setup, missing_notes(merged, fovs, setup)


def test_cells_without_any_embedding_keep_the_table_and_are_left_out_of_it():
    objects, fovs, tables = _with_table(0)
    drug = objects.index[objects["condition"] == "drug"][:12]  # 2% of the cells
    tables["DINO"].loc[drug, [f"d{j}" for j in range(5)]] = np.nan
    setup = Setup(readout="area", features=FEATURES, control=CONTROL, observation_unit="cell")
    result = _quiet(report, objects, fovs, setup, feature_tables=tables)
    assert result.setup.left_out_features is None
    whole = result.results["whole_table"].settings
    assert whole["tables"] == {"DINO": 5} and whole["left_out"] == {"DINO": 12}
    assert (
        "12 cells without any value of DINO, not measured there, left out of these analyses: "
        "drug 12 of 300 (4%); none in the others." in _said(result)
    )


def test_a_table_with_both_cases_reads_the_share_over_the_measured_cells():
    # 100 cells without an embedding; of the 500 others 1% is 5 cells: d0 misses 5, d1 6.
    objects, fovs, tables = _with_table(0)
    table = tables["DINO"]
    table.loc[:99, [f"d{j}" for j in range(5)]] = np.nan
    table.loc[100:104, "d0"] = np.nan
    table.loc[200:205, "d1"] = np.nan
    setup, notes = _attached(objects, fovs, tables)
    assert setup.left_out_features == {"d1": 6 / 500}
    assert any(n.startswith("100 cells without any value of DINO") for n in notes)
    assert any(n.startswith("5 cells with a missing value of DINO") for n in notes)


@pytest.mark.parametrize(("missing", "left"), [(6, None), (12, {"d0": 0.02})])
def test_in_a_table_of_one_column_an_empty_value_is_the_measurement(missing, left):
    objects, fovs, tables = _with_table(0)
    table = tables["DINO"].drop(columns=["d1", "d2", "d3", "d4"])
    table.loc[: missing - 1, "d0"] = np.nan
    setup, notes = _attached(objects, fovs, {"DINO": table})
    assert setup.left_out_features == left
    assert not any("without any value" in n for n in notes)
    assert any(n.startswith("6 cells with a missing value of DINO") for n in notes) is not bool(
        left
    )


def test_a_column_of_another_table_is_left_out_of_its_map_and_its_tests(tmp_path):
    objects, fovs, tables = _with_table(30)
    setup = Setup(readout="area", features=FEATURES, control=CONTROL, observation_unit="cell")
    result = _quiet(report, objects, fovs, setup, feature_tables=tables)
    assert result.setup.left_out_features == {"d4": 0.05}
    whole = result.results["whole_table"].settings
    assert whole["tables"] == {"DINO": 4} and whole["left_out"] == {"DINO": 0}
    spaces = result.results["separation"].spaces.set_index("space")
    assert spaces["features"].to_dict() == {"Combined": 8, "Explainable": 4, "DINO": 4}
    assert (spaces["left_out"] == 0).all()
    assert "4 explainable features and 4 columns of the other table DINO" in _said(result)
    page = _quiet(html_report, result, objects, fovs, tmp_path, feature_tables=tables).read_text()
    assert "shows all 4 explainable features and 4 columns of the other table DINO at once" in page
    assert "d4 (5.0%)" in page


def test_a_table_without_a_column_left_is_not_read_and_alone_is_refused():
    objects, fovs, tables = _with_table(30, every=True)
    setup = Setup(readout="area", features=FEATURES, control=CONTROL, observation_unit="cell")
    result = _quiet(report, objects, fovs, setup, feature_tables=tables)
    assert result.results["whole_table"] is None
    assert list(result.results["separation"].spaces["space"]) == ["Features"]
    assert "No column of DINO is left" in _said(result)
    alone = Setup(control=CONTROL, fingerprint=(), rare=None, tolerances=(0.05,))
    with pytest.raises(ValueError, match="no feature is left to read: every column of DINO"):
        _quiet(report, objects, fovs, alone, feature_tables=tables)


def test_the_static_maps_read_the_same_features():
    objects, fovs = _data(30)
    figures = _quiet(embedding_plots, objects, fovs, _scanned(objects, fovs), umap=False)
    assert "pca" in figures
    few = objects.drop(columns="length")
    with pytest.raises(ValueError, match="the setup has 2, 1 others being missing too often"):
        _quiet(embedding_plots, few, fovs, _scanned(few, fovs), umap=False)


def test_the_page_leaves_out_the_same_features_when_the_repeats_cannot_be_paired(tmp_path):
    # Without repeat_group the report returned the Setup as given, so the page's maps read
    # texture and lost its 30 cells while the report said it was left out.
    objects, fovs = _data(30)
    objects = objects.drop(columns="repeat_group")
    result = _quiet(report, objects, fovs, _scanned(objects, fovs))
    assert result.settings["repeats_unpaired"] == "repeat_group_absent"
    assert result.setup.left_out_features == {"texture": 0.05}
    assert result.setup.control == CONTROL
    _quiet(lambda: embeddings(result, objects, fovs, tmp_path)())
    page = pd.read_csv(tmp_path / "separation.csv")
    pd.testing.assert_frame_equal(
        page, result.results["separation"].table, check_dtype=False, check_exact=False
    )


def test_the_page_maps_the_other_tables_when_the_repeats_cannot_be_paired(tmp_path):
    # The setup kept lost the tables' names too: DINO, read by the report, had no map.
    objects, fovs, tables = _with_table(30)
    objects = objects.drop(columns="repeat_group")
    setup = Setup(readout="area", features=FEATURES[:3], control=CONTROL, observation_unit="cell")
    result = _quiet(report, objects, fovs, setup, feature_tables=tables)
    assert result.settings["repeats_unpaired"] == "repeat_group_absent"
    assert list(result.setup.feature_tables) == ["DINO"]
    merged = attached(objects, fovs, result.setup, tables)[0]
    _quiet(lambda: embeddings(result, merged, fovs, tmp_path)())
    page = pd.read_csv(tmp_path / "separation.csv")
    assert set(page["space"]) == set(result.results["separation"].spaces["space"])
    assert "DINO" in set(page["space"])


def test_the_static_maps_keep_the_figure_of_a_feature_named_pca(tmp_path):
    objects, fovs = _data(0)
    objects = objects.rename(columns={"shape": "PCA", "length": "umap"})
    setup = Setup(readout="area", features=("area", "PCA", "umap"), control=CONTROL)
    _quiet(plots, objects, fovs, setup, features=["PCA", "umap"], folder=tmp_path)
    kept = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    for _ in range(2):  # drawn again, the maps replace their own files only
        _quiet(embedding_plots, objects, fovs, setup, folder=tmp_path)
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {*kept, "pca_embedding.png", "umap_embedding.png"}
    assert set(kept) == {"PCA.png", "umap.png"}
    assert all((tmp_path / name).read_bytes() == data for name, data in kept.items())


def test_the_static_maps_keep_the_parts_of_a_feature_split_into_several_figures(tmp_path):
    objects, fovs = _data(0)
    objects = objects.rename(columns={"shape": "pca", "length": "pca_embedding"})
    features = ("area", "pca", "pca_embedding")
    setup = Setup(readout="area", features=features, control=CONTROL)
    for name in ("pca_embedding_1.png", "pca_embedding_2.png"):  # as plots names two parts
        (tmp_path / name).write_text("kept")
    _quiet(embedding_plots, objects, fovs, setup, umap=False, folder=tmp_path)
    assert (tmp_path / "pca_embedding_embedding.png").exists()
    assert (tmp_path / "pca_embedding_2.png").read_text() == "kept"


def test_a_live_session_keeps_the_columns_it_was_declared_with():
    objects, fovs = _data(30)
    result = _quiet(report, objects, fovs, _scanned(objects, fovs))
    assert result.setup.left_out_features
    assert list(live_session(result.setup).feature_cols) == list(FEATURES)


def test_a_named_feature_costs_only_the_measured_cells():
    # 10 cells without any feature are lost either way; the 20 without f0 alone are its cost.
    objects, fovs = _data(0)
    objects.loc[:9, FEATURES] = np.nan
    objects.loc[100:119, FEATURES[0]] = np.nan
    setup = Setup(readout=FEATURES[1], features=FEATURES, control=CONTROL, observation_unit="cell")
    merged, setup, _ = attached(objects, fovs, setup, None)
    notes = missing_notes(merged, fovs, setup)
    assert any("your settings name them" in n and "So 20 cells of 600" in n for n in notes)
    assert any(n.startswith("10 cells without any value of the explainable") for n in notes)


def test_the_notebook_s_prefixes_leave_out_a_measurement_and_keep_every_cell(tmp_path):
    # The notebook's default route: tables read from CSV, prefixes, novelty, report and page;
    # one measurement has no value for the smallest 5% of the cells.
    objects, fovs = _data(30)
    objects = objects.rename(columns={name: f"Cells_{name}" for name in FEATURES})
    paths = (tmp_path / "objects.csv", tmp_path / "fovs.csv")
    objects.to_csv(paths[0], index=False)
    fovs.to_csv(paths[1], index=False)
    objects, fovs = notebook_steps.read_csv_tables(*paths)
    features = notebook_steps.features_by_prefix(objects, "Cells_")
    setup = _quiet(
        Setup,
        readout="Cells_area",
        features=features,
        control=CONTROL,
        novelty=default_novelty(features),
        observation_unit="cell",
    )
    result = _quiet(report, objects, fovs, setup)
    assert result.setup.left_out_features == {"Cells_texture": 0.05}
    populations = result.results["populations"].populations.settings
    assert populations["observations"] == CELLS and populations["incomplete_observations"] == 0
    assert "Cells_texture (5.0%)" in _said(result)
    _quiet(html_report, result, objects, fovs, tmp_path / "report")
    page = (tmp_path / "report" / "report.html").read_text(encoding="utf-8")
    assert "Cells_texture (5.0%)" in page


def test_a_column_typed_in_full_stays_named():
    objects, _ = _data(30)
    taken = notebook_steps.features_by_prefix(objects, "sha, texture")
    assert taken == ("shape", "texture") and taken.unnamed == ("shape",)
    for features in (taken, copy.copy(taken), pickle.loads(pickle.dumps(taken))):
        setup = Setup(readout="shape", features=features)
        assert type(setup.features) is tuple and setup.unnamed_features == ("shape",)
        assert replace(setup, n_jobs=1).unnamed_features == ("shape",)
        assert with_left_out(objects, setup).left_out_features is None
    assert Setup(readout="shape", features=tuple(taken)).unnamed_features == ()


def _without_a_control_mean() -> tuple[pd.DataFrame, pd.DataFrame, Setup]:
    """The control of R1 has no value of ``texture``, which the 1% rule leaves out."""
    objects, fovs = _data(0)
    first = objects["biological_repeat"].eq(objects["biological_repeat"].iloc[0])
    objects.loc[first & objects["condition"].eq("ctrl"), "texture"] = np.nan
    return objects, fovs, _scanned(objects, fovs, normalize="control_mean")


def test_a_left_out_feature_without_a_control_mean_never_stops_the_report(tmp_path):
    objects, fovs, setup = _without_a_control_mean()
    result = _quiet(report, objects, fovs, setup)
    assert list(result.setup.left_out_features) == ["texture"]
    said = _said(result)
    assert said.count("Not assessed on the values normalised to the control: texture (in") == 1
    assert "the control mean is undefined for texture" in said
    assert _quiet(html_report, result, objects, fovs, tmp_path).exists()
    values = _quiet(result.setup.prepared, objects, fovs)
    assert values["texture"].isna().all()
    alone = replace(setup, features=("shape", "length"), unnamed_features=())
    others = ["area", "shape", "length"]
    pd.testing.assert_frame_equal(values[others], _quiet(alone.prepared, objects, fovs)[others])


def test_the_figures_read_the_same_normalised_values():
    objects, fovs, setup = _without_a_control_mean()
    assert list(_quiet(plots, objects, fovs, setup, features=["area"])) == ["area"]
    assert "pca" in _quiet(embedding_plots, objects, fovs, setup)


NEGATIVE = "-1.5 in every cell, so its control mean is negative"


@pytest.mark.parametrize(
    ("named", "value", "why"),
    [(True, 0.0, "0 in every cell"), (False, 0.0, "0 in every cell"), (True, -1.5, NEGATIVE)],
)
def test_a_feature_with_one_undividable_value_never_stops_the_report(tmp_path, named, value, why):
    objects, fovs = _data(0)
    objects["texture"] = value
    setup = _scanned(objects, fovs, normalize="control_mean")
    features = ("shape", "length", "texture")  # a scan would not offer it
    setup = replace(setup, features=features, unnamed_features=() if named else ("texture",))
    result = _quiet(report, objects, fovs, setup)
    said = _said(result)
    assert said.count(f"Not assessed: texture ({why}).") == 1
    assert "left out of the analyses" not in said  # nothing is missing
    page = _quiet(html_report, result, objects, fovs, tmp_path).read_text()
    assert f"Not assessed: texture ({why})." in page
    # The rest reads as without the feature.
    alone = replace(setup, features=("shape", "length"), unnamed_features=())
    without = _quiet(report, objects, fovs, alone)
    tests = result.discovery.tests.set_index("feature")
    assert tests.loc["texture", ["d", "p_cells"]].isna().all()
    plain = without.discovery.tests.set_index("feature")
    pd.testing.assert_series_equal(
        tests["d"].drop("texture"), plain["d"].drop("texture", errors="ignore")
    )
    groups = [r.results["populations"].populations.labels for r in (result, without)]
    pd.testing.assert_series_equal(*groups)
    assert "pca" in _quiet(embedding_plots, objects, fovs, setup)
    assert list(_quiet(plots, objects, fovs, setup, features=["area"])) == ["area"]


@pytest.mark.parametrize(("value", "why"), [(0.0, "0 in every cell"), (-1.5, NEGATIVE)])
def test_such_a_feature_leaves_the_normalised_maps_and_is_said(value, why):
    objects, fovs = _data(0)
    objects["texture"] = value
    setup = replace(_scanned(objects, fovs), features=("shape", "length", "texture"))
    tables, refused = _quiet(_tables, setup, objects, fovs)
    assert refused is None and "normalised" in tables
    said = _said(_quiet(report, objects, fovs, setup))
    assert f"Not assessed by the maps and the populations: texture ({why})." in said


def test_a_constant_readout_and_a_varying_feature_with_a_zero_control_still_stop():
    objects, fovs = _data(0)
    setup = replace(_scanned(objects, fovs, normalize="control_mean"), unnamed_features=())
    with pytest.raises(ValueError, match="'area' is zero"):
        _quiet(report, objects.assign(area=0.0), fovs, setup)
    drug = objects["condition"].eq("drug")
    for control, word in ((0.0, "zero"), (-1.0, "negative")):
        varying = objects.assign(texture=objects["texture"].where(drug, control))
        with pytest.raises(ValueError, match=f"'texture' is {word}"):
            _quiet(report, varying, fovs, setup)
    for constant in (0.0, -1.0):  # one other cell, and it varies
        other = objects.assign(texture=constant)
        other.loc[other.index[drug][0], "texture"] = 2.0
        with pytest.raises(ValueError, match="'texture' is (zero|negative)"):
            _quiet(report, other, fovs, setup)
    with pytest.raises(ValueError, match="'area' is negative"):
        _quiet(report, objects.assign(area=-1.0), fovs, setup)


def test_the_features_that_cannot_be_divided_are_found_together(monkeypatch):
    objects, fovs, setup = _without_a_control_mean()
    many = [f"empty{i}" for i in range(15)]
    objects = objects.assign(**{name: objects["texture"] for name in many})
    setup = replace(setup, features=(*setup.features, *many), unnamed_features=("texture", *many))
    setup = with_left_out(objects, setup)
    read = []
    real = normalize._control_rows
    monkeypatch.setattr(normalize, "_control_rows", lambda *a, **k: read.append(1) or real(*a, **k))
    assert set(not_divided(setup, objects, fovs, setup.left_out_features)) == {"texture", *many}
    assert len(read) <= 2  # not once per feature


def test_a_named_feature_without_a_control_mean_is_still_refused():
    objects, fovs, setup = _without_a_control_mean()
    with pytest.raises(ValueError, match="'texture' is undefined"):
        _quiet(report, objects, fovs, replace(setup, unnamed_features=()))
