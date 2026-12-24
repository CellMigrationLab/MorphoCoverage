"""Classes compared within the same fields: the biological repeat is the replicate, and an absent
class is a zero for its share and no value for its features."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from morphocoverage.sampling_unit import class_contrast, feature_discovery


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
    assert found.tests["fields"].eq(4).all()
    pd.testing.assert_frame_equal(found.tests, alone.tests)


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
