"""Tests of ``separation``: how far the conditions, and the repeats, separate in a feature space."""

import numpy as np
import pandas as pd
import pytest
from _helpers_feature_tables import KEY, _batch, _cells, _table

from morphocoverage.feature_tables import attach_feature_tables
from morphocoverage.separation import Separation, _scores, separation
from morphocoverage.workflows._html_map_text import NO_NEIGHBOURS, comparison_table, neighbours_part
from morphocoverage.workflows.answers.words import Words


def test_one_well_per_condition_says_a_well_difference_reads_as_a_condition_separation():
    merged, fovs, names = _batch()
    spaces = {"DINO": names}
    unknown = separation(merged, fovs, spaces=spaces).well_line()
    assert unknown.startswith("The wells are not given, so a difference between the wells")
    one = fovs.assign(technical_repeat=fovs["condition"] + fovs["biological_repeat"])
    assert separation(merged, one, spaces=spaces).well_line() == (
        "Each condition is imaged in one well per biological repeat, no within-repeat "
        "technical replication, so a difference between wells reads here as a separation of "
        "the conditions."
    )
    field = fovs["image_file"].str.extract(r"_(\d+)\.tif$")[0].astype(int)
    two = one.assign(technical_repeat=one["technical_repeat"] + (field % 2).astype(str))
    assert separation(merged, two, spaces=spaces).well_line() == ""


def test_one_field_per_condition_and_repeat_is_the_reason_given():
    """Two conditions in the repeat, one field each: no neighbour outside an observation's own
    field has its condition. The line said that no repeat holds two conditions."""
    merged, fovs, names = _batch()
    one = fovs.drop_duplicates(["condition", "biological_repeat"])
    kept = merged[merged["image_file"].isin(one["image_file"])]
    line = separation(kept, one, spaces={"DINO": names}).line("DINO")
    assert line.startswith("DINO: not scored, as no biological repeat with two conditions has a ")
    assert "never come from an observation's own field" in line
    alone = one[one["condition"] == one["condition"].iloc[0]]
    kept = kept[kept["condition"] == one["condition"].iloc[0]]
    line = separation(kept, alone, spaces={"DINO": names}).line("DINO")
    assert line == "DINO: not scored, as no biological repeat holds two conditions."


def test_the_score_of_tied_values_does_not_depend_on_the_order_of_the_rows():
    """Counts tie many observations at the last neighbour's distance: which of them counted
    was the order of the rows, so sorting a table changed the score."""
    objects, fovs, rng = _cells(fields=5, cells=12)
    treated = objects["condition"].eq("a")
    objects["spots"] = rng.poisson(1.5 + 0.5 * treated).astype(float)

    def score(table):
        return separation(table, fovs, spaces={"T": ["spots"]}).spaces

    first = score(objects)
    for seed in range(4):
        shuffled = objects.sample(frac=1, random_state=seed).reset_index(drop=True)
        again = score(shuffled)
        for column in ("share", "chance", "repeat_share", "repeat_chance"):
            np.testing.assert_allclose(again[column], first[column], rtol=1e-12)


def test_observations_all_alike_separate_no_more_than_chance():
    """Every distance tied, each neighbour is any candidate: the share is chance's own."""
    labels, blocks = np.array(["a"] * 8 + ["b"] * 4), np.arange(12)
    shares, chance, _ = _scores(np.ones((12, 2)), labels, blocks, 3)
    np.testing.assert_allclose(shares, chance)


def test_a_field_effect_does_not_read_as_conditions_separating():
    # Audit B, finding 3: 99% against 33% at a field ICC of 0.2 with no condition effect.
    objects, fovs, rng = _cells(fields=6, cells=20)
    n = len(objects)
    field = objects.groupby(KEY[:3], sort=False).ngroup().to_numpy()
    shifts = rng.normal(size=(field.max() + 1, 60))
    values = np.sqrt(0.8) * rng.normal(size=(n, 60)) + np.sqrt(0.2) * shifts[field]
    merged = attach_feature_tables(objects, fovs, {"T": _table(objects, values, "t")}).objects
    found = separation(merged, fovs, spaces={"T": [f"t{j}" for j in range(60)]})
    row = found.spaces.iloc[0]
    assert abs(row["share"] - row["chance"]) < 0.05
    assert abs(row["repeat_share"] - row["repeat_chance"]) < 0.05


def test_a_perfect_separation_of_few_images_reads_100_percent():
    # Audit B, finding 4: six images a condition and repeat, k = 10: a ceiling of 50%.
    objects, fovs, rng = _cells(fields=6, cells=1)
    objects = objects.drop(columns="label_id")
    fovs = objects[KEY[:3]].drop_duplicates().reset_index(drop=True)
    centre = objects["condition"].map({"ctrl": 0.0, "a": 10.0, "b": 20.0}).to_numpy()
    for j in range(3):
        objects[f"x{j}"] = centre + rng.normal(size=len(objects))
    found = separation(objects, fovs, spaces={"X": ["x0", "x1", "x2"]})
    assert found.spaces.loc[0, "share"] == pytest.approx(1.0)
    by_condition = found.table[found.table["score"] == "condition"]
    assert by_condition["k"].eq(5).all()  # the five other images of its condition


def test_repeats_separating_more_than_conditions_are_said_plainly():
    objects, fovs, rng = _cells(fields=4, cells=10)
    n = len(objects)
    repeat = objects["biological_repeat"].map({"R1": 0.0, "R2": 6.0, "R3": 12.0}).to_numpy()
    batch = rng.normal(size=(n, 8)) + repeat[:, None]
    merged = attach_feature_tables(objects, fovs, {"B": _table(objects, batch, "b")}).objects
    merged["x0"] = rng.normal(size=n)
    for j in range(1, 3):
        merged[f"x{j}"] = rng.normal(size=n)
    found = separation(
        merged, fovs, spaces={"B": [f"b{j}" for j in range(8)], "X": ["x0", "x1", "x2"]}
    )
    assert found.repeats_first("B") and not found.repeats_first("X")
    line = found.line("B")
    assert "Within a condition, 100% share the repeat" in line
    assert line.endswith("Here the repeats separate more than the conditions.")
    page = comparison_table(found)
    assert "The repeats separate more than the conditions in B" in page


def test_the_combined_space_is_shown_apart_under_feature_table():
    spaces = pd.DataFrame(
        [
            {"space": "Combined", "features": 9, "share": 0.9, "chance": 0.3, "repeats": 3},
            {"space": "Named features", "features": 3, "share": 0.4, "chance": 0.3, "repeats": 3},
            {"space": "DINO", "features": 6, "share": 0.8, "chance": 0.3, "repeats": 3},
        ]
    ).assign(repeat_share=0.3, repeat_chance=0.3, conditions=3, left_out=0, single=0)
    found = Separation(pd.DataFrame(), spaces, {})
    lines = found.comparison().splitlines()
    assert lines[0].split()[:2] == ["feature", "table"]
    assert [line.split()[0] for line in lines[1:]] == ["DINO", "Named", "Combined"]
    page = comparison_table(found)
    assert "<th>feature table</th>" in page and "Combined: all the tables at once" in page
    assert page.index("DINO") < page.index("Named features") < page.index("Combined")


def test_each_condition_alone_averages_to_the_score_of_its_repeat():
    merged, fovs, names = _batch()
    found = separation(merged, fovs, spaces={"DINO": names})
    alone, table = found.conditions, found.table
    for row in table[table["score"] == "condition"].itertuples():
        mine = alone[alone["group"] == row.group]
        assert mine["observations"].sum() == row.observations
        for column in ("share", "chance"):
            mean = np.average(mine[column], weights=mine["observations"])
            assert mean == pytest.approx(getattr(row, column))


def test_the_bars_of_the_neighbours_start_with_the_clearest_condition(tmp_path):
    alone = pd.DataFrame(
        {
            "space": "all",
            "group": ["r1", "r1", "r1", "r2", "r2", "r2"],
            "condition": ["ctrl", "far", "near"] * 2,
            "share": [0.9, 0.8, 0.2, 0.9, 0.6, 0.2],
            "chance": [0.8, 0.2, 0.2] * 2,
        }
    )
    spaces = pd.DataFrame({"space": ["all"], "share": 0.6, "chance": 0.3, "repeats": 2})
    counted = pd.DataFrame({"space": ["all"], "score": "condition", "k": 10})
    found = {"raw": Separation(counted, spaces, {}, alone)}
    part = neighbours_part(found, "raw", ["all"], (Words(), {}), tmp_path)
    answer, figure = part.answer, part.markup
    assert (
        answer
        == "All conditions together (median of the repeats): 60% of a cell's closest neighbours "
        "are from its own condition. By chance: 30%."
    )
    assert figure.index("far") < figure.index("ctrl") < figure.index("near")
    assert neighbours_part({"raw": None}, "raw", ["all"], (Words(), {}), tmp_path) == NO_NEIGHBOURS
