"""``report.results["answers"]``: one path for features, embeddings and incomplete designs."""

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.sampling_unit._fields_se import fields_se
from morphocoverage.sampling_unit.contrast_sampling import _Draws, _Side, sampling_row
from morphocoverage.workflows import Setup, report
from morphocoverage.workflows._answers import ONE_REPEAT, SINGLE_VALUES, UNSHARED


def experiment(repeats=3, wells=2, fields=6, cells=12, effect=1.5, seed=0, embedding=0):
    """Cells of a control and a drug; ``fields`` one number or that of each well in turn."""
    rng = np.random.default_rng(seed)
    objects, fovs = [], []
    for r in range(repeats):
        for condition in ("control", "drug"):
            for w in range(wells):
                n = fields[w % len(fields)] if isinstance(fields, tuple) else fields
                for f in range(n):
                    name = f"{r}-{condition}-{w}-{f}"
                    place = {
                        "fov_id": name,
                        "condition": condition,
                        "biological_repeat": f"r{r}",
                        "repeat_group": f"r{r}",
                        "technical_repeat": f"{condition}{w}",
                    }
                    fovs.append(place)
                    moved = effect * (condition == "drug") + rng.normal(0, 0.3) + 0.1 * r
                    values = {"area": 20 + moved + rng.normal(size=cells)}
                    values["length"] = 30 + rng.normal(size=cells) + rng.normal(0, 0.3)
                    for e in range(embedding):
                        values[f"e{e}"] = moved * (e % 2) + rng.normal(size=cells)
                    objects.append(pd.DataFrame({**values, **place}))
    return pd.concat(objects, ignore_index=True), pd.DataFrame(fovs)


def answers(objects, fovs, **setup):
    given = {
        "features": ("area", "length"),
        "readout": "area",
        "control": {"condition": "control"},
        **setup,
    }
    return report(objects, fovs, Setup(n_jobs=1, **given)).results["answers"]


def row(found, feature="area"):
    return found.table.set_index("feature").loc[feature]


@pytest.fixture(scope="module")
def three():
    return answers(*experiment())


def test_the_movement_is_that_of_the_fields_drawn_again():
    """Against the exact variance of the mean of whole fields drawn again in their wells."""
    rng = np.random.default_rng(1)
    sides = [[[rng.normal(m, 1, 20) + rng.normal(0, 0.5) for _ in range(6)] for _ in range(2)]
             for m in (1, 0)]  # fmt: skip
    pooled = [np.concatenate([f for unit in side for f in unit]) for side in sides]
    sd = np.sqrt(np.mean([x.var(ddof=1) for x in pooled]))
    # Equal fields: the mean of a well's fields, each with the usual standard error.
    exact = sum(np.var([f.mean() for f in unit], ddof=1) / 6 / 4 for side in sides for unit in side)
    found = sampling_row(*sides, 1.0, np.random.default_rng(2), n_boot=4000, n_close=4000)
    assert found["fields_se"] == pytest.approx(np.sqrt(exact) / sd, rel=0.05)
    assert found["fields_per_well"] == 6


def test_one_field_in_each_well_says_nothing_of_the_fields():
    units = [[np.arange(5.0) + i] for i in range(6)]
    draws = _Draws(np.zeros((10, 3)), np.empty(0), np.zeros((10, 3)))
    assert np.isnan(fields_se(draws, _Side(units), _Side(units)))


def test_three_repeats(three):
    area = row(three)
    assert (area["repeats"], area["repeats_judged"], area["wells"]) == (3, 3, 2)
    assert area["result"] == rules.REPRODUCIBLE and area["advice"] == rules.NOTHING
    assert area["seen"] == area["higher"] == 3 and area["same_direction"]
    assert area["moves_by"] == area["moves_by_expected"]
    assert area["moves_by"] == pytest.approx(
        rules.movement(three.repeats.query("feature == 'area'")["fields_se"])
    )
    assert area["repeats_guide"] == area["follow"] == ""


def test_the_curve_falls_with_the_fields(three):
    curve = three.curve([6, 24])
    now, more = (curve[curve["fields"] == k]["moves_by"].to_numpy() for k in (6, 24))
    assert now == pytest.approx(three.table["moves_by"].to_numpy())
    assert more == pytest.approx(now / 2)


def test_the_rows_of_the_next_experiment(three):
    needs = three.needs.set_index("about")
    assert needs.loc["rare cells", "fields_per_condition"] == 46
    assert needs.loc["smaller differences", "fields_per_well"] > 6
    repeats = three.needs[three.needs["about"] == "reproducible differences"]
    assert repeats["repeats"].tolist() == [6, 12] and repeats["now"].min() >= 1


@pytest.mark.parametrize("held", [1, 2])
def test_one_or_two_repeats_are_judged_for_three(held):
    found = answers(*experiment(repeats=held))
    area = row(found)
    assert area["moves_by_expected"] == pytest.approx(area["moves_by"] * np.sqrt(held / 3))
    assert area["result"] == rules.SEEN and area["follow_first"]
    assert rules.MORE_REPEATS in area["advice"] and np.isnan(area["more_repeats"])
    assert area["repeats_guide"] == "at least 3" if held == 1 else area["repeats_guide"]


def test_one_well_leaves_the_wells_unknown():
    area = row(answers(*experiment(wells=1, fields=30)))
    assert (area["imaged"], area["wells"]) == (rules.WELLS_UNKNOWN, 1)


def test_wells_with_unequal_fields():
    area = row(answers(*experiment(fields=(4, 8))))
    assert area["fields_per_well"] == pytest.approx(6) and np.isfinite(area["moves_by"])


def test_few_fields_are_not_judged():
    found = answers(*experiment(fields=2))
    area = row(found)
    assert (area["imaged"], area["repeats_judged"]) == (rules.NOT_JUDGED, 0)
    assert "fewer than 5" in area["imaged_reason"]
    assert set(found.repeats["shows"]) == {rules.NOT_JUDGED}


def test_without_a_control_there_is_no_result():
    found = answers(*experiment(), control=None)
    assert not found.settings["has_control"] and not len(found.table)
    assert list(found.needs["about"]) == ["mean of each well", "rare cells"]


def test_a_control_of_other_repeats_only():
    objects, fovs = experiment()
    objects, fovs = (
        t[(t["condition"] == "drug") == (t["biological_repeat"] == "r0")].reset_index(drop=True)
        for t in (objects, fovs)
    )
    area = row(answers(objects, fovs))
    assert (area["result"], area["advice"]) == (rules.CANNOT_TEST, rules.CONTROL_TOO)
    assert (area["repeats"], area["imaged_reason"]) == (0, UNSHARED)


def test_repeats_that_are_not_paired():
    objects, fovs = (t.drop(columns="repeat_group") for t in experiment())
    found = answers(objects, fovs)
    assert set(found.table["result"]) == {rules.CANNOT_TEST} and not len(found.repeats)


def test_a_repeat_without_its_control_is_left_out():
    objects, fovs = experiment()
    objects, fovs = (
        t[~((t["condition"] == "control") & (t["biological_repeat"] == "r2"))].reset_index(
            drop=True
        )
        for t in (objects, fovs)
    )
    assert row(answers(objects, fovs))["repeats"] == 2


def test_one_value_for_each_row():
    rng = np.random.default_rng(0)
    rows = [
        {"condition": c, "biological_repeat": f"r{r}", "repeat_group": f"r{r}",
         "area": 5 + 3 * (c == "drug") + rng.normal(),
         "length": 9 + rng.normal()}
        for r in range(4) for c in ("control", "drug")
    ]  # fmt: skip
    found = answers(pd.DataFrame(rows), None)
    area = row(found)
    assert found.settings["sampled"] == "single values"
    assert area["imaged_reason"] == SINGLE_VALUES and rules.FIVE_FIELDS not in area["advice"]
    assert area["result"] in (rules.REPRODUCIBLE, rules.NOT_REPRODUCIBLE)


def test_an_embedding_takes_the_same_path():
    objects, fovs = experiment(embedding=6)
    objects["label_id"] = np.arange(1, len(objects) + 1)
    names = [f"e{i}" for i in range(6)]
    keys = [c for c in objects if c not in ("area", "length", "repeat_group", *names)]
    setup = Setup(control={"condition": "control"}, n_jobs=1, features=("area",), readout="area")
    for held in (3, 1):
        mine, kept = (
            t[t["biological_repeat"].isin([f"r{i}" for i in range(held)])] for t in (objects, fovs)
        )
        table = mine[[*keys, *names]]
        found = report(mine.drop(columns=names), kept, setup, feature_tables={"DINO": table})
        needs = found.results["answers"].needs.set_index("about")
        assert set(needs.loc[["reproducible differences"], "of"]) == {2}  # the area and the table
        whole = found.results["answers"].table.query("kind == 'whole table'").iloc[0]
        if held == 1:
            assert (whole["result"], whole["imaged_reason"]) == (rules.NOT_JUDGED, ONE_REPEAT)
            continue
        assert whole["seen"] == 3 and whole["difference"] > 1
        assert whole["imaged"] != rules.NOT_JUDGED
        reproducible = len(found.results["whole_table"].significant()) == 1
        assert (whole["result"] == rules.REPRODUCIBLE) == reproducible
