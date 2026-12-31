"""Other weights of the feature tables (``workflows.try_table_weights``) on units with a known
truth: one table that separates the conditions and one of noise, and two tables alike."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage._table_weights import Tables, mfa_weights
from morphocoverage.workflows import Setup, report, try_table_weights
from morphocoverage.workflows._feature_space import attached, space
from morphocoverage.workflows._method_scores import method_scores
from morphocoverage.workflows.table_weights import _grid

KEY = ["condition", "biological_repeat", "position_id", "label_id"]
SETUP = Setup(control={"condition": "ctrl"}, observation_unit="cell")


def _data(far, repeats=3, seed=0, fields=4):
    """3 conditions, ``fields`` fields of 8 cells a repeat; one image table of 6 columns for each
    of ``far``, in which each condition lies that far from the one before along its own column."""
    rng = np.random.default_rng(seed)
    objects = pd.DataFrame(
        [
            (c, f"r{r}", f"{c}{r}_{f}", k)
            for c in ("ctrl", "a", "b")
            for r in range(repeats)
            for f in range(fields)
            for k in range(8)
        ],
        columns=KEY,
    )
    fovs = objects.drop(columns="label_id").drop_duplicates().reset_index(drop=True)
    fovs["repeat_group"] = fovs["biological_repeat"]
    tables = {}
    for name, shift in far.items():
        # Each field has its own offset, so the fields of a condition differ.
        offset = objects["position_id"].map(dict(zip(fovs["position_id"], range(len(fovs)))))
        values = rng.normal(size=(len(objects), 6))
        values += rng.normal(scale=0.4, size=(len(fovs), 6))[offset]
        for column, condition in enumerate(("a", "b")):
            values[:, column] += shift * objects["condition"].eq(condition)
        columns = [f"{name}_{i}" for i in range(6)]
        tables[name] = pd.concat([objects[KEY], pd.DataFrame(values, columns=columns)], axis=1)
    return objects, fovs, tables


def _found(far, shares=None, **data):
    objects, fovs, tables = _data(far, **data)
    return try_table_weights(objects, fovs, SETUP, feature_tables=tables, shares=shares)


def test_a_table_of_noise_gets_little_and_the_best_comes_first():
    found = _found({"clear": 2.0, "noise": 0.0})
    table = found.table
    assert found.present == {"clear": 0.5, "noise": 0.5} and found.shares["noise"] <= 0.2
    assert table["score"].is_monotonic_decreasing and len(table) == found.settings["tried"] == 11
    assert dict(table[["clear", "noise"]].iloc[0]) == found.shares
    marked = table[table["weights"] != ""].set_index("weights")
    assert set(marked.index) == {"present", "clear alone", "noise alone"}
    assert marked.loc["noise alone", "noise"] == 1 and marked.loc["present", "noise"] == 0.5
    assert marked["score"].idxmin() == "noise alone"


def test_equal_scores_keep_the_closest_to_the_present_weights():
    objects, fovs, tables = _data({"one": 1.0})
    copy = tables["one"].rename(columns=lambda c: c.replace("one_", "two_"))
    found = try_table_weights(
        objects, fovs, SETUP, feature_tables={"one": tables["one"], "two": copy}
    )
    assert found.table["score"].to_numpy() == pytest.approx(found.table["score"].iloc[0])
    assert found.shares == found.present and "These are the present weights." in found.summary()


def test_the_present_weights_have_the_scores_of_the_report():
    objects, fovs, tables = _data({"clear": 1.0, "other": 0.5})
    found = try_table_weights(objects, fovs, SETUP, feature_tables=tables)
    joined, setup, _ = attached(objects, fovs, SETUP, tables)
    scores = method_scores(joined, fovs, setup).scores
    rows = found.table.set_index("weights")
    (combined,) = set(scores["both"]) - {"clear", "other"}
    for row, name in (("present", combined), ("clear alone", "clear"), ("other alone", "other")):
        read = {"itself": "itself", "apart": "apart", "both": "score"}
        for measure, column in read.items():
            assert rows.loc[row, column] == pytest.approx(scores[measure][name], abs=1e-12)


def test_two_repeats_are_enough_and_one_is_not():
    assert _found({"clear": 2.0, "noise": 0.0}, repeats=2).shares["clear"] >= 0.8
    found = _found({"one": 1.0, "two": 0.0}, repeats=1)
    assert found.shares == {} and not len(found.table)
    assert found.summary().startswith("No weights can be scored")
    assert "share 2 biological repeats" in found.summary()


def test_the_summary_says_what_a_share_of_0_and_the_score_mean():
    tried = [{"clear": 1}, {"clear": 9, "noise": 1}]
    found = _found({"clear": 2.0, "noise": 0.0}, tried)
    said = found.summary()
    assert "The best weights for these data: " in said and "The present weights (" in said
    assert ("a table is not used: noise." in said) == (found.shares["noise"] == 0)
    assert "The 4 highest scores: " in said and "not a test of a difference" in said
    assert said.endswith("The report keeps its own weights.")


def test_the_shares_given_take_the_place_of_the_grid():
    found = _found({"clear": 1.0, "noise": 0.0}, shares=[{"clear": 3, "noise": 1}])
    # Beside them, the present weights and each table alone.
    assert sorted(found.table["clear"]) == [0, 0.5, 0.75, 1]
    with pytest.raises(ValueError, match="not given"):
        _found({"clear": 1.0, "noise": 0.0}, shares=[{"other": 1}])
    with pytest.raises(ValueError, match="at least 0"):
        _found({"clear": 1.0, "noise": 0.0}, shares=[{"clear": 0}])


def test_one_table_has_no_weights_to_try():
    with pytest.raises(ValueError, match="two or more"):
        _found({"clear": 1.0})


def test_named_features_are_a_table_and_the_report_keeps_its_weights():
    objects, fovs, tables = _data({"clear": 1.0, "noise": 0.0})
    objects = objects.assign(area=np.random.default_rng(5).normal(size=len(objects)))
    setup = Setup(
        readout="area", features=("area",), control={"condition": "ctrl"}, observation_unit="cell"
    )
    asked = [{"clear": 1}]
    found = try_table_weights(objects, fovs, setup, feature_tables=tables, shares=asked)
    assert list(found.present.values()) == [0.5, 0.25, 0.25]
    kept = space(report(objects, fovs, setup, feature_tables=tables).setup)[1]
    assert not kept.shares and list(kept.sharing().values()) == [1, 2, 2]


@pytest.mark.parametrize("tables", range(2, 9))
def test_the_grid_is_modest_and_holds_each_table_alone(tables):
    names = [str(i) for i in range(tables)]
    grid = _grid(names)
    assert len(grid) <= 21 and len({tuple(g.values()) for g in grid}) == len(grid)
    for shares in grid:
        assert sum(shares.values()) == pytest.approx(1)
    for name in names:
        assert {n: float(n == name) for n in names} in grid


def test_shares_weigh_the_tables_by_their_first_axis():
    z = np.random.default_rng(3).normal(size=(200, 5))
    tables = Tables({"a": ("0", "1", "2"), "b": ("3", "4")}, named=())
    names = [str(i) for i in range(5)]
    weights = mfa_weights(z, names, tables.weighted({"a": 0.8, "b": 0.2}))
    first = [
        np.linalg.svd((z * weights)[:, held] - (z * weights)[:, held].mean(axis=0))[1][0] ** 2 / 199
        for held in ([0, 1, 2], [3, 4])
    ]
    assert first == pytest.approx([0.8, 0.2])
    assert not mfa_weights(z, names, tables.weighted({"a": 1.0}))[3:].any()


def test_what_was_left_out_is_said():
    objects, fovs, tables = _data({"clear": 1.0, "noise": 0.0})
    lost = ["b2_0", "b2_1", "b2_2", "b1_0", "b1_1", "b1_2"]  # b keeps two repeats with one field
    noise = tables["noise"]
    noise.loc[noise["position_id"].isin(lost), [c for c in noise if c not in KEY]] = np.nan
    asked = [{"clear": 1}, {"noise": 1}]
    found = try_table_weights(objects, fovs, SETUP, feature_tables=tables, shares=asked)
    assert found.settings["fields_left_out"] == 6 and found.settings["pairs"] == [("ctrl", "a")]
    assert "6 fields without a complete observation" in found.summary()
    assert "ctrl and b and a and b" in found.summary()
