"""The extraction methods compared (owner, 30 December 2026): the score of each, the same as the one
of a parameter search; the versions of one model, which share its weight; and the clustered order of
the embeddings."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from _helpers_entry import SET, coverage_record, feature_output, write_manifest, write_record

from morphocoverage._table_weights import Tables
from morphocoverage.sampling_unit import TrialScoreOptions, score_parameter_trial
from morphocoverage.sampling_unit._condition_similarity import feature_groups, table_tree
from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows._entry_export import open_feature_output, read_set
from morphocoverage.workflows._feature_space import attached, space, weight_words
from morphocoverage.workflows._guided_tables import versions
from morphocoverage.workflows._html_methods import _each, _missing
from morphocoverage.workflows._method_scores import method_scores
from morphocoverage.workflows._whole_table import rows_of_tables

KEY = ["condition", "biological_repeat", "image_file", "label_id"]
CHANNELS = ("DNA", "ER")


def _model(meta: pd.DataFrame, far: float, seed: int, model: str = "dino") -> pd.DataFrame:
    """An embedding of 4 columns for each channel, in which ``drug`` lies ``far`` from ``ctrl``."""
    rng = np.random.default_rng(seed)
    table = meta[KEY].copy()
    for channel in CHANNELS:
        for i in range(4):
            values = rng.normal(size=len(meta)) + far * meta["condition"].eq("drug")
            table[f"{channel}__Cells__{model}_{i:03d}"] = values
    return table


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[pd.DataFrame, str]], Setup]:
    """3 conditions, 3 repeats, 3 fields of 12 cells, 2 named features that do not differ, a model
    that separates ``drug`` and one that does not."""
    meta = pd.DataFrame(
        [
            {
                "condition": c,
                "biological_repeat": f"r{r}",
                "repeat_group": f"r{r}",
                "image_file": f"{c}{r}{f}.tif",
                "label_id": k,
            }
            for c in ("ctrl", "drug", "other")
            for r in range(3)
            for f in range(3)
            for k in range(12)
        ]
    )
    rng = np.random.default_rng(1)
    objects = meta.assign(area=rng.normal(size=len(meta)), shape=rng.normal(size=len(meta)))
    fovs = meta.drop(columns="label_id").drop_duplicates().reset_index(drop=True)
    tables = {
        "clear": (_model(meta, 3.0, 2), "non-explainable"),
        "blind": (_model(meta, 0.0, 3, "other"), "non-explainable"),
    }
    setup = Setup(
        readout="area",
        features=("area", "shape"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    return objects, fovs, tables, setup


def _scored(objects, fovs, tables, setup):
    joined, setup, _ = attached(objects, fovs, setup, tables)
    return joined, setup, method_scores(joined, fovs, setup)


def test_the_methods_are_ordered_by_the_scores_of_a_parameter_search():
    objects, fovs, tables, setup = _tables()
    joined, setup, found = _scored(objects, fovs, tables, setup)
    assert list(found.scores) == ["itself", "apart", "both"]
    options = TrialScoreOptions(aggregate="mean", observation_unit="cell")
    asked = {"features": setup.feature_tables["clear"], "options": options}
    methods = ("neighbour_all", "distance", "both")  # written out: the page's order and meaning
    alone = [score_parameter_trial(joined, fovs, method=m, **asked).score for m in methods]
    for scores, own in zip(found.scores.values(), alone, strict=True):
        assert next(iter(scores)) == "clear"
        assert set(scores) == {"Combined", "Named features", "clear", "blind"}
        assert scores["clear"] == pytest.approx(own, abs=0)
    clear = found.pairs[found.pairs["method"].eq("clear")]
    itself = clear[clear["measure"].eq("itself")].set_index("condition")["score"]
    assert itself["drug"] > 0.9 and itself["ctrl"] < 0.6  # ctrl and other are alike
    apart = clear[clear["measure"].eq("apart")]
    assert len(apart) == 3  # every two of three conditions
    alike = apart[~apart[["condition", "reference"]].eq("drug").any(axis=1)]["score"].item()
    assert alike < apart["score"].max() / 3


def test_with_many_conditions_a_dot_is_one_condition():
    names = list("abcdefgh")
    rows = [(a, b, 2.0 if "a" in (a, b) else 1.0) for a, b in combinations(names, 2)]
    rows = pd.DataFrame(rows, columns=["condition", "reference", "score"])
    assert len(_each(rows, few=True)) == 28 and "a and b" in _each(rows, few=True)
    dots = _each(rows, few=False)
    assert list(dots) == names and dots["a"] == 2.0 and dots["b"] == pytest.approx(8 / 7)
    assert np.mean(list(dots.values())) == pytest.approx(rows["score"].mean())


def test_one_repeat_ranks_by_the_first_question_alone():
    objects, fovs, tables, setup = _tables()
    one = {n: (t[t["biological_repeat"].eq("r0")], tag) for n, (t, tag) in tables.items()}
    first = [table[table["biological_repeat"].eq("r0")] for table in (objects, fovs)]
    assert list(_scored(*first, one, setup)[2].scores) == ["itself"]


def _without(setting, dropped):
    """The scores of ``_tables`` without the ``dropped`` images."""
    objects, fovs, tables, setup = setting
    held = [t[~t["image_file"].isin(dropped)] for t in (objects, fovs)]
    fewer = {n: (t[~t["image_file"].isin(dropped)], tag) for n, (t, tag) in tables.items()}
    return _scored(*held, fewer, setup)[2]


def test_a_condition_in_one_repeat_keeps_its_first_score_and_is_named():
    lost = [f"other{r}{f}.tif" for r in (1, 2) for f in range(3)]
    found = _without(_tables(), lost)
    own = found.pairs[found.pairs["method"].eq("clear")].groupby("measure").size()
    assert own.to_dict() == {"itself": 3, "apart": 1, "both": 1}
    assert found.unpaired == [("ctrl", "other"), ("drug", "other")]
    assert "ctrl and other" in _missing(found) and "drug and other" in _missing(found)


def test_repeats_that_cannot_be_paired_give_no_ranking():
    objects, fovs, tables, setup = _tables()
    apart = [t.drop(columns="repeat_group") for t in (objects, fovs)]
    fewer = {
        n: (t.drop(columns="repeat_group", errors="ignore"), tag) for n, (t, tag) in tables.items()
    }
    found = _scored(*apart, fewer, setup)[2]
    assert not found.scores and not len(found.pairs)


def test_a_condition_with_one_field_a_repeat_does_not_take_the_ranking_away():
    lost = [f"other{r}{f}.tif" for r in range(3) for f in (1, 2)]
    found = _without(_tables(), lost)
    assert list(found.scores) == ["itself", "apart", "both"]
    assert set(found.pairs["condition"]) | set(found.pairs["reference"]) == {"", "ctrl", "drug"}
    assert found.unpaired == [("ctrl", "other"), ("drug", "other")]


def test_a_set_that_cannot_be_scored_is_named_with_the_reason():
    objects, fovs, tables, setup = _tables()
    flat = tables["blind"][0].copy()
    flat[[c for c in flat if c not in KEY]] = 1.0
    found = _scored(objects, fovs, {**tables, "blind": (flat, "non-explainable")}, setup)[2]
    assert "blind" not in found.scores["both"] and found.unscored["blind"]
    assert _missing(found).startswith("blind has no score")


def test_a_field_without_cells_is_left_out_for_all_and_counted():
    objects, fovs, tables, setup = _tables()
    held = objects["image_file"].ne("drug00.tif")
    fewer = {n: (t[t["image_file"].ne("drug00.tif")], tag) for n, (t, tag) in tables.items()}
    _, _, found = _scored(objects[held], fovs, fewer, setup)
    assert found.left_out == 1
    kept = fovs[fovs["image_file"].ne("drug00.tif")]
    _, _, without = _scored(objects[held], kept, fewer, setup)
    assert without.left_out == 0
    assert found.scores == without.scores


def test_one_set_of_features_has_no_ranking():
    objects, fovs, _, setup = _tables()
    assert method_scores(objects, fovs, setup) is None


def test_the_versions_of_a_model_share_its_weight():
    columns = {"named": ["a"], "v1": ["b"], "v2": ["c"], "model": ["d"]}
    models = {"v1": "dino", "v2": "dino"}
    apart = Tables(columns, named=["named"]).sharing()
    assert apart == {"named": 1, "v1": 3, "v2": 3, "model": 3}
    shared = Tables(columns, named=["named"], models=models)
    assert shared.sharing() == {"named": 1, "v1": 4, "v2": 4, "model": 2}
    assert shared.placed({"a": 0, "b": 1, "d": 2}).sharing() == {"named": 1, "v1": 2, "model": 2}
    alone = Tables({"v1": ["b"], "v2": ["c"], "model": ["d"]}, named=[], models=models)
    assert alone.sharing() == {"v1": 2, "v2": 2, "model": 1}


def test_the_report_says_which_tables_are_versions_of_one_model():
    objects, fovs, tables, setup = _tables()
    again = {**tables, "clear, large": tables["clear"]}
    _, plain, held = attached(objects, fovs, setup, again)
    assert weight_words(plain).endswith("the 3 image models together for the other half")
    from morphocoverage.workflows._feature_space import table_lines

    assert any(
        "clear and clear, large have the same column names" in s for s in table_lines(plain, held)
    )
    models = {"clear": "dino", "clear, large": "dino"}
    declared = Setup(
        readout="area",
        features=("area", "shape"),
        control={"condition": "ctrl"},
        observation_unit="cell",
        table_models=models,
    )
    _, declared, held = attached(objects, fovs, declared, again)
    assert "the 2 image models together" in weight_words(declared)
    assert "are versions of one model and share its weight" in weight_words(declared)
    assert not any("same column names" in line for line in table_lines(declared, held))
    assert space(declared)[1].models == models
    with pytest.raises(ValueError, match="table_models names tables that were not given: gone"):
        attached(objects, fovs, Setup(readout="area", table_models={"gone": "dino"}), tables)


def test_the_versions_of_a_model_are_read_from_a_morphofeature_run(tmp_path):
    folder = feature_output(tmp_path)
    record = coverage_record(folder)
    record["tables"]["shape"]["model"] = "morphoembed:dino"
    write_record(folder / "coverage" / SET, record)
    write_manifest(folder)
    output = open_feature_output(folder)
    assert versions(read_set(output, SET)) == {"shape": "morphoembed:dino"}


def test_the_rows_of_a_table_whose_columns_carry_its_name_say_it_once():
    objects, fovs, tables, setup = _tables()
    _, setup, _ = attached(objects, fovs, setup, {**tables, "large": tables["clear"]})
    rows = rows_of_tables(setup)
    assert [r for r in rows if r.startswith("large")] == ["large", "large: DNA", "large: ER"]
    assert rows["large: DNA"][0] == "large: DNA__Cells__dino_000"


def test_two_tables_are_alike_when_they_place_the_observations_alike():
    rng = np.random.default_rng(4)
    first, other = rng.normal(size=(200, 5)), rng.normal(size=(200, 5))
    turned = first @ np.linalg.qr(rng.normal(size=(5, 5)))[0]  # the same distances, no equal column
    z = np.column_stack([first, turned, other])
    tree = table_tree(z, [range(5), range(5, 10), range(10, 15)])
    groups = feature_groups(tree)
    assert groups[0] == groups[1] != groups[2]
    assert table_tree(np.full((200, 2), np.nan), [[0], [1]]) is None


def test_the_page_compares_the_methods_and_clusters_the_embeddings(tmp_path):
    objects, fovs, tables, setup = _tables()
    result = report(objects, fovs, setup, feature_tables=tables)
    html_report(result, objects, fovs, tmp_path, feature_tables=tables)
    page = (tmp_path / "report.html").read_text()
    assert ">Side by side</button>" in page and ">Ranking</button>" in page
    assert page.count('class="alikes methods"') == 1
    assert ">As listed</button>" in page and page.count('class="hm-data"') == 1
    for name in (
        "neighbours.png",
        "method_ranking.png",
        "method_scores.csv",
        "whole_tables_clustered.png",
    ):
        assert (tmp_path / "figures" / name).is_file(), name
    assert page.count('class="rank-track"') == 12 and page.count('class="rank-score"') == 12
    scores = pd.read_csv(tmp_path / "figures" / "method_scores.csv")
    assert set(scores["method"]) == {"Combined", "Named features", "clear", "blind"}
