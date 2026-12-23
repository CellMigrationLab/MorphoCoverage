"""The lab datasets in data/lab: cards complete, tables valid, the paper's numbers reproduced."""

import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from morphocoverage import check_tables

LAB = Path(__file__).resolve().parents[1] / "data" / "lab"
sys.path.insert(0, str(LAB))
import catalog

IDS = catalog.ids()


@pytest.mark.parametrize("dataset_id", IDS)
def test_the_card_is_complete_and_follows_the_rules(dataset_id):
    assert catalog.check_card(catalog.read_card(dataset_id)) == []


def test_a_readout_that_is_no_feature_is_a_problem_of_the_card(tmp_path, monkeypatch):
    # The card passed, and DATASET.md printed an empty description of the readout (#572).
    card = {**catalog.read_card("cct8_cdm_morphology"), "readout": "does_not_exist"}
    assert ["readout 'does_not_exist'" in p for p in catalog.check_card(card)] == [True]
    text = (LAB / "cct8_cdm_morphology" / "card.toml").read_text()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "card.toml").write_text(text)
    monkeypatch.setattr(catalog, "HERE", tmp_path)
    with pytest.raises(ValueError, match="the card of 'cct8_cdm_morphology', not 'other'"):
        catalog.read_card("other")


def test_a_lab_run_that_fails_leaves_the_earlier_results(tmp_path, monkeypatch):
    # The scan and the check were replaced first, the report of an earlier run kept (#575).
    import run_lab

    monkeypatch.setattr(catalog, "RESULTS", tmp_path)

    def written(text, fails=False):
        def write(dataset_id, out):
            (out / "scan.txt").write_text(text)
            if fails:
                raise RuntimeError("the report failed")
            (out / "run.txt").write_text(text)
            return 0.0

        return write

    def found():
        return {str(p.relative_to(tmp_path)): p.read_text() for p in tmp_path.rglob("*.txt")}

    for text in ("first", "second"):
        monkeypatch.setattr(run_lab, "_write", written(text))
        run_lab.run("a")
        assert found() == {"a/scan.txt": text, "a/run.txt": text}
    monkeypatch.setattr(run_lab, "_write", written("third", fails=True))
    with pytest.raises(RuntimeError, match="the report failed"):
        run_lab.run("a")
    assert found() == {"a/scan.txt": "second", "a/run.txt": "second"}
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


@pytest.mark.parametrize("dataset_id", IDS)
def test_the_tables_pass_check_tables_without_errors(dataset_id):
    data = catalog.load(dataset_id)
    result = check_tables(
        *data.tables,
        feature_cols=data.feature_cols,
        observation_unit=data.observation_unit,
        control=data.control,
    )
    assert result.errors == []
    # Every warning is either fixed or explained in the card; this dataset has none.
    assert result.warnings == []


@pytest.mark.parametrize("dataset_id", IDS)
def test_dataset_md_is_the_rendering_of_the_card(dataset_id):
    assert (LAB / dataset_id / "DATASET.md").read_text() == catalog.render(dataset_id)


@pytest.mark.parametrize("dataset_id", IDS)
def test_the_design_counts_in_the_card_match_the_tables(dataset_id):
    data = catalog.load(dataset_id)
    counts = data.card["design"].get("counts", {})
    objects = data.objects
    assert len(objects) == counts[f"{data.observation_unit}s"]
    assert objects["condition"].nunique() == counts["conditions"]
    assert objects["biological_repeat"].nunique() == counts["biological_repeats"]
    assert len(data.fovs) == len(data.fovs.drop_duplicates())


@pytest.mark.parametrize("dataset_id", IDS)
def test_hierarchy_placeholders_are_the_agreed_words(dataset_id):
    data = catalog.load(dataset_id)
    for column in ("condition", "biological_repeat", "technical_repeat"):
        values = set(data.objects[column])
        assert "" not in values  # empty means "not recorded", which the tables never leave
        assert not {v for v in values if v.lower() in {"none", "nan", "na", "unknown"}}


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    return abs(a.mean() - b.mean()) / np.sqrt(pooled)


def _randomization_p(a: np.ndarray, b: np.ndarray, pairs: int) -> float:
    """The papers' test: Cohen's d against 10,000 random relabellings of the pooled cells,
    corrected (Bonferroni) for every pair of conditions in the figure."""
    x = np.concatenate([a, b])
    x -= x.mean()  # the centred sums of one side give the other's, and the pooled variance
    total, n, m = (x**2).sum(), len(a), len(b)
    rng = np.random.default_rng(0)
    sums = np.array([x[:n].sum(), *(rng.permutation(x)[:n].sum() for _ in range(10_000))])
    within = total - sums**2 / n - sums**2 / m
    d = np.abs(sums) * (1 / n + 1 / m) / np.sqrt(within / (n + m - 2))
    assert d[0] == pytest.approx(_cohen_d(a, b))
    return min(1.0, pairs * np.mean(d >= d[0] * (1 - 1e-12)))


def _against_control(objects: pd.DataFrame, feature: str) -> dict[str, float]:
    values = {c: g.to_numpy(float) for c, g in objects.groupby("condition")[feature]}
    pairs = len(values) * (len(values) - 1) // 2
    control = values.pop("siCTRL")
    return {c: _randomization_p(control, v, pairs) for c, v in values.items()}


def test_the_papers_p_values_are_reproduced():
    """The cards' corrected p-values, to their order of magnitude, and which changes count as
    significant (#573): the cell-level test of the papers, not the report's own verdict."""
    objects = catalog.load("cct8_cdm_morphology").objects
    area, ratio = _against_control(objects, "Area"), _against_control(objects, "AR")
    assert area["siCCT8#5"] == pytest.approx(0.061, abs=0.01) and area["siCCT8#5"] > 0.05
    assert area["siCCT8#8"] == pytest.approx(0.0084, abs=0.004)
    assert max(ratio.values()) <= 3 * 2e-4  # printed as 0.0003, the smallest it can be
    screen = _against_control(catalog.load("cct8_filopodia_screen").objects, "Filopodia number")
    unchanged = {"siMAP4K4#5", "siNF2#7", "siNF2#17"}
    assert {c for c, p in screen.items() if p > 0.05} == unchanged
    assert all(screen[c] == 1.0 for c in unchanged)
    assert screen["siMAP4K4#6"] <= 78 * 2e-4  # printed as 0.0078, the smallest it can be


def test_cct8_screen_reproduces_the_papers_counts_means_and_effect_sizes():
    """Fig. 2C: n per condition, the pooled siCTRL, and the deposit's Cohen's d (4 decimals)."""
    objects = catalog.load("cct8_filopodia_screen").objects
    x = "Filopodia number"
    per = objects[objects.condition != "siCTRL"].groupby("condition")[x]
    assert per.size().min() == 76 and per.size().max() == 113  # "n = 76-113 cells per condition"
    control = objects.loc[objects.condition == "siCTRL", x].to_numpy(float)
    assert len(control) == 555 and objects["experiment"].nunique() == 6  # "pools ... 6 sets"
    # Cohen's d against the pooled siCTRL, from the deposit's Stats/ table.
    paper_d = {
        "siMAP4K4#5": 0.0962,
        "siMAP4K4#6": 0.5021,
        "siNF2#7": 0.2274,
        "siNF2#17": 0.1929,
        "siMINK1#3": 0.5115,
        "siMINK1#10": 0.7487,
        "siCCT8#5": 0.9926,
        "siCCT8#8": 0.9708,
        "siCSNK1A1#5": 1.2404,
        "siCSNK1A1#11": 1.1563,
        "siSCRIB#6": 1.0703,
        "siSCRIB#7": 1.0439,
    }
    for condition, d in paper_d.items():
        values = objects.loc[objects.condition == condition, x].to_numpy(float)
        assert round(_cohen_d(control, values), 4) == pytest.approx(d, abs=1e-4), condition
    # The claimed direction: the four hits lower, below the pooled control mean of 56.9.
    means = per.mean()
    for hit in ("siMINK1", "siCSNK1A1", "siSCRIB", "siCCT8"):
        assert (means[means.index.str.startswith(hit)] < control.mean()).all()


def test_cdm_morphology_reproduces_the_papers_counts_and_effect_sizes():
    """Fig. 5E: n per condition and the deposit's Cohen's d for area and aspect ratio."""
    objects = catalog.load("cct8_cdm_morphology").objects
    sizes = objects.groupby("condition").size()
    assert sizes.to_dict() == {"siCTRL": 53, "siCCT8#5": 63, "siCCT8#8": 58}  # "n > 53"
    assert objects["biological_repeat"].nunique() == 3
    # Cohen's d against siCTRL, from the deposit's Stats/ tables.
    paper_d = {"Area": (0.4362, 0.5682), "AR": (1.5631, 1.5430)}
    control = objects[objects.condition == "siCTRL"]
    for feature, (d5, d8) in paper_d.items():
        for condition, d in (("siCCT8#5", d5), ("siCCT8#8", d8)):
            values = objects.loc[objects.condition == condition, feature].to_numpy(float)
            got = _cohen_d(control[feature].to_numpy(float), values)
            assert round(got, 4) == pytest.approx(d, abs=1e-4), (feature, condition)
    # "smaller, more rounded cells": both siRNAs lower than siCTRL in every repeat.
    means = objects.groupby(["biological_repeat", "condition"])[["Area", "AR"]].mean()
    for feature in ("Area", "AR"):
        table = means[feature].unstack()
        assert (table[["siCCT8#5", "siCCT8#8"]].lt(table["siCTRL"], axis=0)).all().all()


def test_glioma_tracks_keep_the_sources_duplicated_tracks_and_its_design():
    """The owner's track table: counts, the 28 tracks exported twice, one well per siRNA."""
    data = catalog.load("cct7_cct8_glioma_cdm_tracks")
    objects = data.objects
    assert objects.groupby("source_condition").size().to_dict() == {
        "siCCT7#3": 92,
        "siCCT7#6": 92,
        "siCCT8#5": 119,
        "siCCT8#8": 103,
        "siCTRL_CCT7": 75,
        "siCTRL_CCT8": 109,
    }
    assert len(data.fovs) == data.card["design"]["counts"]["fields"]
    # Tracks in two results files of the same siRNA and repeat: same number, same metrics.
    key = ["experiment", "condition", "biological_repeat", "label_id", *data.feature_cols]
    twice = objects[objects.duplicated(key, keep=False)]
    assert len(twice) == 2 * data.card["design"]["counts"]["duplicated_tracks"]
    assert twice.groupby(key).size().eq(2).all()
    wells = objects.groupby(["experiment", "condition", "biological_repeat"])["technical_repeat"]
    assert wells.nunique().eq(1).all()
    # Hypothesis 4's directions: both CCT8 siRNAs slower than their set's siCTRL in every repeat.
    speed = objects[objects.experiment == "CCT8"].groupby(["biological_repeat", "condition"])
    table = speed["Mean Speed"].mean().unstack()
    assert table[["siCCT8#5", "siCCT8#8"]].lt(table["siCTRL"], axis=0).all().all()


def _downloadable(dataset_id):
    return catalog.read_card(dataset_id)["source"]["repository"] != "owner"


def _convert_module(dataset_id):
    spec = importlib.util.spec_from_file_location("convert", LAB / dataset_id / "convert.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.network
@pytest.mark.parametrize("dataset_id", [i for i in IDS if _downloadable(i)])
def test_convert_rebuilds_the_stored_tables_from_the_pinned_source(dataset_id):
    module = _convert_module(dataset_id)
    objects, fovs = module.build_tables(module.read_source(module.fetch_member()))
    for frame, name in ((objects, "objects"), (fovs, "fovs")):
        stored = pd.read_csv(LAB / dataset_id / f"{name}.csv.gz", dtype=str, keep_default_na=False)
        rebuilt = pd.read_csv(
            io.StringIO(frame.to_csv(index=False)), dtype=str, keep_default_na=False
        )
        pd.testing.assert_frame_equal(stored, rebuilt)


def _served_zip(tmp_path, monkeypatch, member: str, data: bytes) -> tuple[str, str]:
    """A zip archive served in place of the download: its URL and md5."""
    import hashlib
    import shutil
    import urllib.request
    import zipfile

    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(member, data)
    monkeypatch.setattr(
        urllib.request, "urlretrieve", lambda url, path: shutil.copyfile(archive, path)
    )
    return "https://example.org/source.zip", hashlib.md5(archive.read_bytes()).hexdigest()


def test_the_archive_is_hashed_in_chunks_never_read_whole_577(tmp_path, monkeypatch):
    # The md5 read the whole archive into memory (381 MB for CCT8 CDM morphology).
    import convert_tools

    url, md5 = _served_zip(tmp_path, monkeypatch, "data/table.csv", b"a,b\n1,2\n")

    def whole(self):
        raise AssertionError(f"{self} read whole")

    monkeypatch.setattr(Path, "read_bytes", whole)
    assert convert_tools.fetch_zip_member(url, md5, "data/table.csv") == b"a,b\n1,2\n"
    with pytest.raises(SystemExit, match="expected"):
        convert_tools.fetch_zip_member(url, "0" * 32, "data/table.csv")


def _filopodia_source(**changed) -> pd.DataFrame:
    """A small source of the filopodia screen, as read_source returns it."""
    source = pd.DataFrame(
        {
            "Condition": ["siCTRL", "siCTRL", "siCCT8#5", "siCCT8#5"],
            "Filopodia number": [3.0, 5.0, 1.0, 0.0],
            "Repeat": [1.0, 2.0, 1.0, 2.0],
            "dataset": "CCT8",
            "source_row": range(2, 6),
        }
    )
    for column, (row, value) in changed.items():
        source.loc[row, column.replace("_", " ")] = value
    return source


@pytest.mark.parametrize(
    ("change", "column"),
    [
        ({"Repeat": (1, 1.8)}, "Repeat"),  # truncated to repeat 1, merged with it
        ({"Repeat": (1, 0.0)}, "Repeat"),
        ({"Filopodia_number": (2, 5.9)}, "Filopodia number"),  # a count truncated to 5
        ({"Filopodia_number": (2, -1.0)}, "Filopodia number"),
        ({"Filopodia_number": (2, np.inf)}, "Filopodia number"),
    ],
)
def test_fractional_or_impossible_ids_and_counts_are_refused_not_truncated_576(change, column):
    module = _convert_module("cct8_filopodia_screen")
    objects, _ = module.build_tables(_filopodia_source())  # whole numbers: converted
    assert sorted(objects["Filopodia number"]) == [0, 1, 3, 5]
    with pytest.raises(SystemExit, match=f"{column}.*row") as error:
        module.build_tables(_filopodia_source(**change))
    assert "whole number" in str(error.value)


def test_whole_numbers_name_the_source_rows_576():
    import convert_tools

    source = pd.DataFrame({"TRACK_ID": [0, 10.7, 3], "source_row": [2, 3, 4]})
    with pytest.raises(SystemExit, match="TRACK_ID.*row 3: 10.7"):
        convert_tools.whole_numbers(source, "TRACK_ID", minimum=0)
    assert convert_tools.whole_numbers(source.drop(1), "TRACK_ID", 0).tolist() == [0, 3]
    with pytest.raises(SystemExit, match="not numbers"):
        convert_tools.whole_numbers(source.assign(TRACK_ID="1"), "TRACK_ID", 0)


def test_the_glioma_card_claims_no_check_convert_does_not_make_574():
    # The card said Unique_ID and File_name were checked by convert.py, which never reads
    # them; only experiment_nb is checked (against Repeat).
    dropped = catalog.read_card("cct7_cct8_glioma_cdm_tracks")["columns"]["dropped"]
    source = (LAB / "cct7_cct8_glioma_cdm_tracks" / "convert.py").read_text()
    for column in ("Unique_ID", "File_name"):
        entry = next(e for e in dropped if e.startswith(column) or f" {column}" in e)
        assert f'source["{column}"]' not in source
        assert "not checked" in entry, entry
    checked = next(e for e in dropped if "experiment_nb" in e)
    assert 'source["experiment_nb"]' in source and "checked by convert.py" in checked
