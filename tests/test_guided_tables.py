"""The guided session reads its CSV tables with the declared identity columns as text (#659):
``position_id`` ``001`` and ``01`` stay two fields, numeric columns stay typed."""

import pandas as pd
import pytest

from morphocoverage.feature_tables import attach_feature_tables
from morphocoverage.workflows._guided_tables import tagged
from morphocoverage.workflows.guided import _load

KEY = ["condition", "biological_repeat", "technical_repeat", "position_id"]
# Four observations as written to CSV: "001" and "01" in one technical repeat, technical
# repeats "01" and "1", the same label 5 in every mask, and two time points of one field.
CSV = """condition,biological_repeat,technical_repeat,position_id,mask_file,label_id,t,z,\
stage_x,area
ctrl,2026_01_01,01,001,a.tif,5,0,0,1.5,1.0
ctrl,2026_01_01,01,001,a.tif,5,1,0,1.5,2.0
ctrl,2026_01_01,01,01,b.tif,5,0,0,2.5,3.0
ctrl,2026_01_01,1,001,c.tif,5,0,0,3.5,4.0
"""
FOVS = """condition,biological_repeat,technical_repeat,position_id
ctrl,2026_01_01,01,001
ctrl,2026_01_01,01,01
ctrl,2026_01_01,1,001
"""
# The feature table in another row order: each value is ten times the observation's area.
EMBEDDING = """condition,biological_repeat,technical_repeat,position_id,label_id,t,z,dino_0
ctrl,2026_01_01,1,001,5,0,0,40.0
ctrl,2026_01_01,01,01,5,0,0,30.0
ctrl,2026_01_01,01,001,5,1,0,20.0
ctrl,2026_01_01,01,001,5,0,0,10.0
"""


def _never(prompt):
    raise AssertionError(f"nothing should be asked: {prompt!r}")


def _write(folder, **texts):
    paths = {}
    for name, text in texts.items():
        paths[name] = folder / f"{name}.csv"
        paths[name].write_text(text)
    return paths


def test_identity_text_keeps_fields_apart_and_joins_each_row_to_its_own(tmp_path):
    paths = _write(tmp_path, objects=CSV, fovs=FOVS, dino=EMBEDDING)
    objects, fovs, tables, _ = _load(
        _never, lambda _: None, paths["objects"], paths["fovs"], {"dino": paths["dino"]}
    )
    assert objects["position_id"].tolist() == ["001", "001", "01", "001"]
    assert objects["technical_repeat"].tolist() == ["01", "01", "01", "1"]
    assert fovs[KEY].drop_duplicates().shape[0] == 3
    # Label IDs, planes, time points and coordinates stay numbers.
    for column in ("label_id", "t", "z"):
        assert pd.api.types.is_integer_dtype(objects[column])
    assert pd.api.types.is_float_dtype(objects["stage_x"])
    attached = attach_feature_tables(objects, fovs, tagged(tables))
    (column,) = attached.columns["dino"]
    joined = attached.objects
    assert joined[column].tolist() == pytest.approx((joined["area"] * 10).tolist())
    assert joined.groupby(KEY).ngroups == 3


def test_a_missing_identity_value_stays_missing_and_is_refused(tmp_path):
    blank = CSV.replace("ctrl,2026_01_01,01,01,b.tif", "ctrl,2026_01_01,01,,b.tif")
    paths = _write(tmp_path, objects=blank, fovs=FOVS, dino=EMBEDDING)
    objects, fovs, tables, _ = _load(
        _never, lambda _: None, paths["objects"], paths["fovs"], {"dino": paths["dino"]}
    )
    values = objects["position_id"].tolist()
    assert values[:2] == ["001", "001"] and pd.isna(values[2]) and values[3] == "001"
    assert "nan" not in objects["position_id"].dropna().tolist()
    with pytest.raises(ValueError):
        attach_feature_tables(objects, fovs, tagged(tables))


def test_declared_group_columns_are_text_and_others_are_not_guessed(tmp_path):
    from morphocoverage.workflows._guided_tables import text_identity

    paths = _write(tmp_path, objects=CSV.replace(",area\n", ",area,well,plate\n", 1))
    lines = paths["objects"].read_text().splitlines()
    lines[1:] = [f"{line},0{i},00{i}" for i, line in enumerate(lines[1:], 1)]
    paths["objects"].write_text("\n".join(lines) + "\n")
    text = text_identity({"group_cols": ["well"], "fov_col": "position_id"})
    objects, _, _, _ = _load(_never, lambda _: None, paths["objects"], None, {}, text)
    assert objects["well"].tolist() == ["01", "02", "03", "04"]
    assert objects["plate"].tolist() == [1, 2, 3, 4]
    with pytest.raises(TypeError):
        text_identity({"group_cols": "well"})


def test_group_cols_given_as_a_generator_still_reach_the_setup():
    """``text_identity`` reads ``group_cols`` once and stores it back (#664 review): a
    generator is not used up before ``Setup`` reads it, which would pool every group."""
    from morphocoverage.workflows._guided_tables import text_identity
    from morphocoverage.workflows.setup import Setup

    fields = {"group_cols": (c for c in ["dish"]), "fov_col": "position_id"}
    assert "dish" in text_identity(fields)
    assert fields["group_cols"] == ("dish",)
    assert Setup(**fields).group_cols == ("dish",)
