"""Other weights of the feature tables (``workflows.try_table_weights``) on units with a known
truth: one table that separates the conditions and one of noise, and two tables alike."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage._table_weights import Tables, mfa_weights
from morphocoverage.sampling_unit import TrialScoreOptions, score_parameter_trial
from morphocoverage.sampling_unit._trial_methods import both_together
from morphocoverage.workflows import Setup, report, try_table_weights
from morphocoverage.workflows._feature_space import attached, space, space_weights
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


def test_a_table_of_noise_gets_little_and_the_choice_holds_on_the_repeat_left_out():
    found = _found({"clear": 2.0, "noise": 0.0})
    assert found.present == {"clear": 0.5, "noise": 0.5}
    assert (found.chosen["noise"] <= 0.2).all() and found.shares["noise"] <= 0.2
    score = found.table.set_index("weights")["score"]
    assert score["chosen"] > score["present"] > score["noise alone"]


def test_with_tables_alike_the_present_weights_are_not_beaten_beyond_chance():
    gained = []
    tried = [{"one": one, "two": 1 - one} for one in (0, 0.2, 0.8, 1)]
    for seed in range(10):
        found = _found({"one": 1.0, "two": 1.0}, tried, seed=seed)
        score = found.table.set_index("weights")["score"]
        gained.append(score["chosen"] - score["present"])
    # Judged on repeats that did not choose, a choice between equals gains nothing.
    assert np.mean(gained) < 2 * np.std(gained, ddof=1) / np.sqrt(len(gained))


def test_the_labels_of_the_repeat_left_out_do_not_change_its_choice():
    objects, fovs, tables = _data({"clear": 1.0, "other": 0.7})
    before = try_table_weights(objects, fovs, SETUP, feature_tables=tables).chosen
    swap = {"a": "b", "b": "ctrl", "ctrl": "a"}
    last = fovs["biological_repeat"].eq("r2")
    new = fovs["condition"].where(~last, fovs["condition"].map(swap))
    by_field = dict(zip(fovs["position_id"], new, strict=True))
    held = [t.assign(condition=t["position_id"].map(by_field)) for t in (objects, fovs)]
    shuffled = {n: t.assign(condition=t["position_id"].map(by_field)) for n, t in tables.items()}
    after = try_table_weights(*held, SETUP, feature_tables=shuffled).chosen
    first, second = (t[t["left_out"] == "r2"] for t in (before, after))
    pd.testing.assert_frame_equal(first, second)


def test_the_judged_score_is_the_two_parts_in_the_repeat_left_out():
    objects, fovs, tables = _data({"clear": 1.0, "other": 0.5})
    found = try_table_weights(objects, fovs, SETUP, feature_tables=tables)
    joined, setup, _ = attached(objects, fovs, SETUP, tables)
    columns, blocks = space(setup)
    weights = space_weights(joined, fovs, setup, columns, blocks)  # the report's own
    options = TrialScoreOptions(aggregate="mean", observation_unit="cell")
    pairs = [("ctrl", "a"), ("ctrl", "b"), ("a", "b")]
    parts = [
        score_parameter_trial(
            joined, fovs, features=columns, method=m, pairs=pairs, weights=weights, options=options
        ).repeats
        for m in ("neighbour_all", "distance")
    ]
    own, apart = (p[p["repeat"] == "r1"].rename(columns={"value": "score"}) for p in parts)
    present = found.table.set_index("weights").loc["present"]
    assert present["r1"] == pytest.approx(both_together(own, apart)["score"].mean(), abs=1e-12)
    assert present["score"] == pytest.approx(present[["r0", "r1", "r2"]].astype(float).mean())


@pytest.mark.parametrize("repeats", [1, 2])
def test_with_fewer_than_three_repeats_nothing_is_judged(repeats):
    found = _found({"one": 1.0, "two": 0.0}, repeats=repeats)
    assert found.shares == {} and not len(found.table)
    assert found.summary().startswith("Nothing can be judged")
    assert f"there are {repeats}." in found.summary()


def test_the_summary_gives_no_score_for_the_weights_chosen_on_every_repeat():
    said = _found({"clear": 1.0, "noise": 0.0}).summary()
    assert "On a repeat not used to choose them" in said
    assert "have no score of their own" in said and "keeps its present weights" in said


def test_a_choice_is_among_the_shares_given():
    found = _found({"clear": 1.0, "noise": 0.0}, shares=[{"clear": 3, "noise": 1}])
    assert found.settings["tried"] == 2 and found.shares == {"clear": 0.75, "noise": 0.25}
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
    lost = ["b2_0", "b2_1", "b2_2"]  # b keeps one field in r2, so shares two repeats only
    noise = tables["noise"]
    noise.loc[noise["position_id"].isin(lost), [c for c in noise if c not in KEY]] = np.nan
    asked = [{"clear": 1}, {"noise": 1}]
    found = try_table_weights(objects, fovs, SETUP, feature_tables=tables, shares=asked)
    assert found.settings["fields_left_out"] == 3 and found.settings["pairs"] == [("ctrl", "a")]
    assert "3 fields without a complete observation" in found.summary()
    assert "ctrl and b and a and b" in found.summary()
