"""One row per image (``field_summary``, #602): counts with the cells cut by the border, density
over the analysed area, and each feature summarised by its declared kind, with why a number is
missing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage import validate_input_tables
from morphocoverage.field_summary import summarise_fields

KEY = ["condition", "biological_repeat", "position_id"]
KINDS = {"area": "linear", "axis": ("angle", 180), "x": "position", "d0": "embedding"}


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Field 1: three cells; 2: one cell; 3: none; and field 1 of another repeat: two cells."""
    names = [("R1", 1)] * 3 + [("R1", 2)] + [("R2", 1)] * 2
    objects = pd.DataFrame(names, columns=["biological_repeat", "position_id"])
    objects.insert(0, "condition", "control")
    objects["area"] = [1.0, 2.0, 6.0, 5.0, np.nan, np.nan]
    objects["axis"] = [170.0, 10.0, 0.0, 45.0, 0.0, 90.0]
    objects["x"], objects["d0"] = 1.0, 2.0
    fovs = pd.DataFrame(
        [("control", "R1", 1), ("control", "R1", 2), ("control", "R1", 3), ("control", "R2", 1)],
        columns=KEY,
    )
    return objects, fovs.assign(analysed=[2.0, 4.0, 4.0, np.nan], cut=[1, 0, 0, 2])


def test_each_number_and_each_reason():
    objects, fovs = _tables()
    found = summarise_fields(objects, fovs, kinds=KINDS, area_col="analysed", border_col="cut")
    table = found.table
    assert found.observation_unit == "fov" and table[KEY].equals(fovs[KEY])
    assert table["n_objects"].tolist() == [4, 1, 0, 4]
    np.testing.assert_allclose(table["density"], [2.0, 0.25, 0.0, np.nan])
    np.testing.assert_allclose(table["area_mean"], [3.0, 5.0, np.nan, np.nan])
    np.testing.assert_allclose(table["area_median"], [2.0, 5.0, np.nan, np.nan])
    np.testing.assert_allclose(table["area_sd"], [np.sqrt(7), np.nan, np.nan, np.nan])
    assert table["area_n"].tolist() == [3, 1, 0, 0] and table["axis_n"].tolist() == [3, 1, 0, 2]
    # 170 and 10 degrees of an axis are 20 degrees apart: their mean is 0, not 90.
    mean = table["axis_circular_mean"]
    assert min(mean[0], 180 - mean[0]) < 1e-9 and mean[1] == pytest.approx(45)
    assert table["axis_circular_spread"][0] == pytest.approx(1 - (1 + 2 * np.cos(np.pi / 9)) / 3)
    np.testing.assert_allclose(table["axis_circular_spread"][[1, 3]], [0, 1], atol=1e-9)
    assert found.settings["not_summarised"] == ["x", "d0"]
    assert not [c for c in table if c.startswith(("x_", "d0"))]
    why = {
        (r.position_id, r.biological_repeat, r.statistic): r.reason
        for r in found.reasons.itertuples()
    }
    assert why[(1, "R2", "density")] == "no_area"
    assert why[(2, "R1", "area_sd")] == "too_few_objects"
    assert why[(3, "R1", "area_mean")] == why[(3, "R1", "axis_circular_spread")] == "no_objects"
    assert why[(1, "R2", "area_median")] == "no_defined_value"
    assert why[(1, "R2", "axis_circular_mean")] == "no_direction"
    numbers = table.drop(columns=KEY)
    assert len(why) == len(found.reasons) == int(numbers.isna().sum().sum())


def test_the_order_of_the_rows_changes_nothing_and_no_table_is_touched():
    objects, fovs = _tables()
    kept = objects.copy(), fovs.copy()
    one = summarise_fields(objects, fovs, kinds=KINDS).table
    two = summarise_fields(objects.sample(frac=1, random_state=1), fovs, kinds=KINDS).table
    pd.testing.assert_frame_equal(one, two)
    pd.testing.assert_frame_equal(objects, kept[0])
    pd.testing.assert_frame_equal(fovs, kept[1])


def test_the_summary_is_read_as_a_table_of_fields():
    objects, fovs = _tables()
    table = summarise_fields(objects, fovs, kinds=KINDS).table
    data = validate_input_tables(
        table, fovs=fovs, feature_cols=["n_objects", "area_mean"], observation_unit="fov_summary"
    )
    assert data.n_observations == len(fovs)


def test_a_plane_without_cells_is_counted_when_the_planes_are_given():
    objects, fovs = _tables()
    objects["z"] = [0, 0, 1, 0, 0, 1]
    with pytest.raises(ValueError, match="pass planes"):
        summarise_fields(objects, fovs, kinds={"area": "linear"})
    planes = fovs.merge(pd.DataFrame({"z": [0, 1]}), how="cross")
    found = summarise_fields(objects, fovs, kinds={"area": "linear"}, planes=planes)
    assert found.table["n_objects"].tolist() == [2, 1, 1, 0, 0, 0, 1, 1]
    assert found.settings["key"] == [*KEY, "z"]
    for wrong, says in (
        (planes.iloc[1:], "does not name"),
        (planes[planes["position_id"] != 3], "same fields"),
        (pd.concat([planes, planes.iloc[:1]]), "each plane once"),
        (planes.drop(columns="z"), "no column z"),
    ):
        with pytest.raises(ValueError, match=says):
            summarise_fields(objects, fovs, kinds={"area": "linear"}, planes=wrong)


@pytest.mark.parametrize(
    ("more", "says"),
    [
        ({"kinds": {"axis": "angle"}}, "after which it repeats"),
        ({"kinds": {"axis": ("angle", 0)}}, "after which it repeats"),
        ({"kinds": {"area": ("linear", 2)}}, "a kind is"),
        ({"kinds": {"area": "log"}}, "a kind is"),
        ({"kinds": {"volume": "linear"}}, "no column volume"),
        ({"area_col": "size"}, "no column 'size'"),
        ({"area_col": "cut"}, "positive areas"),
        ({"border_col": "analysed"}, "a count for every image"),
        ({"border_col": "condition"}, "must hold numbers"),
    ],
)
def test_what_cannot_be_summarised_is_refused(more, says):
    objects, fovs = _tables()
    with pytest.raises(ValueError, match=says):
        summarise_fields(objects, fovs, **{"kinds": {"area": "linear"}, **more})


def test_an_acquisition_without_any_cell_is_all_zeros():
    objects, fovs = _tables()
    found = summarise_fields(objects.iloc[:0], fovs, kinds={"area": "linear"})
    assert found.table["n_objects"].tolist() == [0] * 4
    assert set(found.reasons["reason"]) == {"no_objects", "no_area"}
