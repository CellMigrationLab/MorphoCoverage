"""Classes compared within the same fields: the biological repeat is the replicate, and an absent
class is a zero for its share and no value for its features."""

import importlib
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from morphocoverage.sampling_unit import class_contrast, feature_discovery
from morphocoverage.sampling_unit._within_fields import Pairs, field_test

contrast_module = importlib.import_module("morphocoverage.sampling_unit.class_contrast")


def _tables(repeats: int = 4, fields: int = 3, ratio: float = 1.5):
    """Two conditions of different patients; positive cells are ``ratio`` times larger in every
    patient of ``dcis`` and the same in ``healthy``."""
    rng = np.random.default_rng(0)
    cells, images = [], []
    for condition in ("healthy", "dcis"):
        for patient in range(repeats):
            level = rng.lognormal(3, 0.3)
            name = {"condition": condition, "biological_repeat": f"{condition}{patient}"}
            for field in range(fields):
                key = {**name, "position_id": f"{condition}{patient}_{field}"}
                images.append(key)
                for label, n in (("negative", 30), ("ki67", 5)):
                    effect = ratio if label == "ki67" and condition == "dcis" else 1.0
                    area = level * effect * rng.lognormal(0, 0.1, n)
                    cells += [{**key, "object_class": label, "area": a} for a in area]
    return pd.DataFrame(cells), pd.DataFrame(images)


ASKED = {"features": ["area"], "class_col": "object_class", "class_reference": "negative"}


def test_each_condition_is_read_alone_with_its_repeats_as_n():
    objects, fovs = _tables()
    found = class_contrast(objects, fovs, **ASKED)
    tests = found.tests.set_index("condition")
    assert tests["repeats"].eq(4).all()
    assert tests.loc["dcis", "effect"] == pytest.approx(1.5, rel=0.1)
    assert tests.loc["dcis", "q"] < 0.05 < tests.loc["healthy", "q"]
    means = objects.groupby(["condition", "biological_repeat", "object_class"])["area"].mean()
    wide = np.log(means.loc["dcis"].unstack())
    expected = stats.ttest_rel(wide["ki67"], wide["negative"]).pvalue
    assert tests.loc["dcis", "p"] == pytest.approx(expected)
    text = found.summary()
    assert "reproducible across repeats" in text and "by construction" in text
    assert tests["evidence_level"].to_dict() == {
        "dcis": "reproducible",
        "healthy": "not a candidate",
    }
    assert tests.loc["dcis", "fields"] == 12


def test_a_class_absent_from_a_field_or_a_repeat_is_a_zero_share_and_no_value():
    objects, fovs = _tables(repeats=3)
    gone = objects["object_class"].eq("ki67") & objects["biological_repeat"].eq("dcis0")
    one = objects["object_class"].eq("ki67") & objects["position_id"].eq("dcis1_0")
    found = class_contrast(objects[~(gone | one)], fovs, **ASKED)
    shares = found.composition.query("`class` == 'ki67'").set_index("biological_repeat")
    assert shares.loc["dcis0", ["share", "fields_with", "fields"]].tolist() == [0, 0, 3]
    assert shares.loc["dcis1", "fields_with"] == 2
    row = found.tests.set_index("condition").loc["dcis"]
    assert row["repeats"] == 2 and np.isnan(row["p"]) and "fewer than 3" in row["status"]
    # Two repeats: the cells are compared, and the text says what a third repeat would add.
    assert row["q_cells"] < 0.05 and row["d"] > 1 and row["evidence_level"] == "exploratory"
    assert "differs here (exploratory)" in found.summary()
    assert "at least 3 biological repeats" in " ".join(found.summary().split())
    assert row["fields"] == 5


def test_classes_that_never_share_a_field_are_not_compared():
    """The two classes differ only because their fields differ."""
    objects, fovs = _tables(ratio=1.0)
    bright = objects["position_id"].str.endswith("_0")
    objects.loc[bright, "area"] *= 1.5
    apart = objects[bright == objects["object_class"].eq("ki67")]
    found = class_contrast(apart, fovs, **ASKED)
    assert found.tests["fields"].eq(0).all() and found.tests["repeats"].eq(0).all()
    assert found.tests[["p", "q", "p_cells", "q_cells", "effect"]].isna().all(axis=None)
    assert "not tested: no field holds both classes" in found.summary()
    # One more field a repeat, with both classes: only that field is read.
    mixed = objects["position_id"].str.endswith("_1")
    found = class_contrast(
        pd.concat([apart[~mixed.loc[apart.index]], objects[mixed]]), fovs, **ASKED
    )
    alone = class_contrast(objects[mixed], fovs, **ASKED)
    assert found.tests["fields"].eq(4).all() and found.tests["fields_one_class"].eq(8).all()
    column = "fields_one_class"  # the only difference
    pd.testing.assert_frame_equal(
        found.tests.drop(columns=column), alone.tests.drop(columns=column)
    )


def _dense_fields(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positive cells sit mostly in dense fields, where every cell is brighter. Inside a field the
    two classes are alike."""
    rng = np.random.default_rng(seed)
    cells = []
    for patient in range(4):
        level = rng.normal(0, 0.1)
        for field in range(6):
            dense = field % 2
            key = {"condition": "dcis", "biological_repeat": f"p{patient}"}
            key["position_id"] = f"p{patient}_{field}"
            label = np.where(rng.random(40) < (0.5 if dense else 0.1), "ki67", "negative")
            area = np.exp(3 + level + 0.5 * dense + rng.normal(0, 0.2) + rng.normal(0, 0.2, 40))
            cells += [{**key, "object_class": c, "area": a} for c, a in zip(label, area)]
    objects = pd.DataFrame(cells)
    keys = ["condition", "biological_repeat", "position_id"]
    return objects, objects[keys].drop_duplicates()


def test_a_class_commoner_in_dense_fields_is_not_called_different(monkeypatch):
    """No difference inside any field: pooling the fields of a repeat finds one, this does not."""
    monkeypatch.setattr(contrast_module, "N_PERMUTATIONS", 199)
    pooled, cells, repeats = [], [], []
    for seed in range(60):
        objects, fovs = _dense_fields(seed)
        row = class_contrast(objects, fovs, **ASKED).tests.iloc[0]
        cells.append(row["p_cells"] <= 0.05)
        repeats.append(row["p"] <= 0.05)
        means = objects.groupby(["biological_repeat", "object_class"])["area"].mean().unstack()
        pooled.append(stats.ttest_rel(*np.log(means).T.to_numpy()).pvalue <= 0.05)
    assert np.mean(pooled) > 0.6
    assert np.mean(cells) <= 0.12 and np.mean(repeats) <= 0.12


def test_the_difference_is_taken_inside_each_field_then_averaged():
    """By hand: two fields that differ in level, one of them with a single positive cell."""
    rows = [("a", "ki67", v) for v in (3.0, 5.0)] + [("a", "negative", v) for v in (1.0, 3.0)]
    rows += [("b", "ki67", -8.0), ("b", "negative", -10.0), ("b", "negative", -12.0)]
    rows += [("c", "negative", 90.0), ("d", "ki67", -90.0)]
    objects = pd.DataFrame(rows, columns=["position_id", "object_class", "area"])
    objects = objects.assign(condition="dcis", biological_repeat="p0")
    fovs = objects[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    row = class_contrast(objects, fovs, **ASKED).by_repeat.iloc[0]
    # Differences 2 and 3, weights 2*2/4 = 1 and 1*2/3; fields c and d hold one class.
    assert row["effect"] == pytest.approx((2 * 1 + 3 * 2 / 3) / (1 + 2 / 3))
    assert row[["fields", "fields_one_class"]].tolist() == [2, 2]
    test = class_contrast(objects, fovs, **ASKED).tests.iloc[0]
    assert test["cells_status"].startswith("too few") and test["fields_one_class"] == 2


def test_the_shuffles_inside_the_fields_give_the_exact_p():
    """Two fields small enough to list every labelling."""
    values = np.array([1.0, 2.5, 7.0, 4.0, 11.0, 13.0, 12.0])
    is_class = np.array([1, 0, 1, 0, 0, 1, 1], dtype=bool)
    field = np.array([0, 0, 0, 0, 1, 1, 1])
    d, p, _ = field_test({"r": Pairs(values, is_class, field)}, 20000, np.random.default_rng(1))

    def one(chosen: tuple[int, ...]) -> float:
        mask = np.isin(np.arange(7), chosen)
        total = squares = weights = 0.0
        for here in (field == 0, field == 1):
            a, b = values[here & mask], values[here & ~mask]
            weight = len(a) * len(b) / (len(a) + len(b))
            total, weights = total + weight * (a.mean() - b.mean()), weights + weight
            squares += ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        return total / weights / np.sqrt(squares / (7 - 4))

    every = [one((*a, *b)) for a in combinations(range(4), 2) for b in combinations((4, 5, 6), 2)]
    assert d == pytest.approx(one((0, 2, 5, 6)))
    assert p == pytest.approx(np.mean(np.abs(every) >= abs(d) - 1e-9), abs=0.015)


def test_the_marker_that_makes_the_class_is_shown_and_leaves_the_correction():
    objects, fovs = _tables()
    marker = objects["object_class"].eq("ki67") * 50.0
    objects["marker"] = marker + np.random.default_rng(4).normal(100, 1, len(objects))
    asked = {**ASKED, "features": ["area", "marker"]}
    found = class_contrast(objects, fovs, **asked, defined_by=["marker"])
    rows = found.tests.set_index("feature")
    assert rows.loc["marker", ["p", "q", "p_cells", "q_cells"]].isna().all(axis=None)
    assert rows.loc["marker", "d"].gt(1).all() and rows.loc["marker", "effect"].gt(1).all()
    only = class_contrast(objects, fovs, **ASKED).tests
    np.testing.assert_array_equal(rows.loc["area", "q"], only["q"])
    np.testing.assert_array_equal(rows.loc["area", "q_cells"], only["q_cells"])
    assert "not tested: the classes were made from this feature" in found.summary()
    with pytest.raises(ValueError, match="names no declared feature"):
        class_contrast(objects, fovs, **ASKED, defined_by=["marker"])


def test_the_two_levels_are_those_of_feature_discovery():
    """One condition, its classes named as conditions of the same repeats: the same numbers."""
    objects, fovs = _tables()
    objects, fovs = (t[t["condition"] == "dcis"] for t in (objects, fovs))
    row = class_contrast(objects, fovs, **ASKED).tests.iloc[0]
    apart = objects.assign(condition=objects["object_class"])
    apart["position_id"] += apart["object_class"]
    images = apart[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    for table in (apart, images):
        table["repeat_group"] = table["biological_repeat"]
    other = feature_discovery(
        apart, images, features=["area"], control={"condition": "negative"}
    ).tests.iloc[0]
    assert row["d"] == pytest.approx(other["d"], rel=0.02)
    assert row["p"] == pytest.approx(other["p_paired"]) and row["repeats"] == other["repeats"]
    assert row["evidence_level"] == other["evidence_level"] == "reproducible"


def test_a_feature_that_can_be_negative_is_compared_by_differences():
    objects, fovs = _tables()
    objects["area"] -= objects["area"].mean()
    found = class_contrast(objects, fovs, **ASKED)
    assert set(found.tests["values"]) == {"raw"}
    ratio = {**ASKED, "scales": {"area": "ratio"}}
    with pytest.raises(ValueError, match="not positive"):
        class_contrast(objects, fovs, **ratio)


def test_a_cell_without_a_class_is_left_out_and_counted():
    objects, fovs = _tables()
    objects.loc[objects.index[:7], "object_class"] = None
    found = class_contrast(objects, fovs, **ASKED)
    assert found.settings["without_class"] == 7
    assert "Left out, without a class: 7 cells" in found.summary()
    assert found.composition["observations"].sum() == len(objects) - 7


@pytest.mark.parametrize(
    ("dtype", "names"),
    [
        ("string", {"negative": "negative", "ki67": "ki67"}),
        ("Int64", {"negative": 0, "ki67": 1}),
        ("boolean", {"negative": False, "ki67": True}),
    ],
)
def test_a_missing_class_of_a_nullable_column_is_left_out_as_any_other(dtype, names):
    """Pandas' own missing value stopped the comparison: "boolean value of NA is ambiguous"."""
    objects, fovs = _tables(repeats=3, fields=2)
    objects.loc[objects.index[:7], "object_class"] = None
    named = pd.Series([names.get(v) for v in objects["object_class"]], objects.index, object)
    asked = {**ASKED, "class_reference": names["negative"]}
    plain, typed = (
        class_contrast(objects.assign(object_class=column), fovs, **asked)
        for column in (named, named.astype(dtype))
    )
    assert typed.settings["without_class"] == plain.settings["without_class"] == 7
    for part in ("tests", "by_repeat", "composition"):
        pd.testing.assert_frame_equal(getattr(typed, part), getattr(plain, part))


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"class_col": "kind"}, "names no column"),
        ({"class_col": "area"}, "cannot also be a feature"),
        ({"class_col": "condition"}, "not what class"),
        ({"class_reference": "stroma"}, "is not a class"),
    ],
)
def test_a_column_that_is_no_class_is_refused(change, says):
    objects, fovs = _tables(repeats=1)
    with pytest.raises(ValueError, match=says):
        class_contrast(objects, fovs, **{**ASKED, **change})


def test_classes_of_two_types_that_print_alike_are_refused():
    objects, fovs = _tables(repeats=1)
    objects["object_class"] = objects["object_class"].map({"negative": 1, "ki67": "1"})
    with pytest.raises(ValueError, match="read alike"):
        class_contrast(objects, fovs, **{**ASKED, "class_reference": 1})


def test_the_example_of_the_documentation_runs():
    page = Path(__file__).parents[1] / "docs/advanced/report/conditions.md"
    text = page.read_text(encoding="utf-8").split("## Classes of cells", 1)[1]
    objects, fovs = _tables()
    names = {"objects": objects, "fovs": fovs}
    exec(re.search(r"```python\n(.*?)```", text, re.DOTALL)[1], names)  # noqa: S102 - our own page
    assert len(names["found"].tests) == 2


def test_one_patient_named_alike_in_two_conditions_is_two_repeats():
    """The pairing is within a condition, so folder names shared by conditions never join them."""
    objects, fovs = _tables()
    for table in (objects, fovs):
        table["biological_repeat"] = table["biological_repeat"].str[-1]
    assert class_contrast(objects, fovs, **ASKED).tests["repeats"].tolist() == [4, 4]
