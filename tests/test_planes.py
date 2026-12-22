"""Tests of ``planes``: z, c and t planes are not fields, and ``planes_as_features``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _helpers_tables import _agree, _error_titles, _four_cell_tables, _planes

from morphocoverage import planes_as_features, validate_input_tables
from morphocoverage.planes import CHANNEL_ONE_STAIN, CHANNEL_PER_IMAGE
from morphocoverage.workflows import Setup


def test_a3_plane_coordinates_are_never_features_and_the_pivot_splits_them():
    cells = _planes()
    fovs = cells[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    for plane in ("z", "c", "t", "z0", "z1"):
        table = cells.assign(**{plane: cells["z"]})
        accepted, check = _agree(table, fovs, feature_cols=["area", plane])
        assert not accepted and "within-field coordinate" in _error_titles(check)[0]
        assert "planes_as_features" in check.errors[0].fix
    table, names = planes_as_features(cells, fovs, features=["area"])
    assert names == ["area_z0", "area_z1", "area_z2"]
    assert len(table) == 8 and "z" not in table.columns and "image_file" not in table.columns
    first = cells[(cells.position_id == "p0") & (cells.label_id == 1)].sort_values("z")
    assert table.loc[0, names].tolist() == first["area"].tolist()
    data = validate_input_tables(table, fovs=fovs, feature_cols=names, observation_unit="cell")
    assert len(data.fovs) == 2 and data.n_observations == 8  # the field stays one FOV
    with pytest.raises(ValueError, match="cannot be matched across planes"):
        planes_as_features(cells.drop(columns="label_id"), fovs, features=["area"])
    with pytest.raises(ValueError, match="one to one"):
        planes_as_features(pd.concat([cells, cells.iloc[:1]]), fovs, features=["area"])
    with pytest.raises(ValueError, match="has no row at z=0"):
        planes_as_features(cells.iloc[1:], fovs, features=["area"])
    # Per-plane files with no position identifier: each "field" is one plane.
    files = cells.drop(columns="position_id")
    with pytest.raises(ValueError, match="names planes, not stage positions"):
        planes_as_features(
            files, files[["condition", "biological_repeat", "image_file"]], features=["area"]
        )
    # The split names are what a Setup declares: pivot first, then set up.
    setup = Setup(readout="area_z0", features=tuple(names[1:]), observation_unit="cell")
    assert setup.columns == names
    assert setup.prepared(table, fovs) is table


def test_p5_10_planes_as_features_missing_planes_and_cellpatcher_z0():
    rows = []
    for position in ("p0", "p1"):
        depth = 3 if position == "p0" else 4  # stacks of different depth
        for label in (1, 2):
            planes = range(depth) if label == 1 else range(1, 3)  # label 2 spans two planes
            rows += [
                {
                    "condition": "A",
                    "biological_repeat": "r1",
                    "position_id": position,
                    "label_id": label,
                    "z": z,
                    "area": 10.0 * label + z,
                }
                for z in planes
            ]
    stack = pd.DataFrame(rows)
    fovs = stack[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    with pytest.raises(ValueError, match="allow_missing_planes=True"):
        planes_as_features(stack, fovs, features=["area"])
    wide, names = planes_as_features(stack, fovs, features=["area"], allow_missing_planes=True)
    assert names == ["area_z0", "area_z1", "area_z2", "area_z3"]
    assert len(wide) == 4 and int(wide[names].isna().sum().sum()) == 16 - 11
    assert wide.loc[(wide.position_id == "p0") & (wide.label_id == 1), "area_z3"].isna().all()
    # CellPatcher's z0 is the z axis; a patch spanning planes is refused.
    patches = stack.drop(columns="z").assign(z0=stack["z"], z1=stack["z"] + 1)
    wide_z0, names_z0 = planes_as_features(
        patches, fovs, features=["area"], allow_missing_planes=True
    )
    assert names_z0 == names and wide_z0[names].equals(wide[names])
    with pytest.raises(ValueError, match="span several planes"):
        planes_as_features(patches.assign(z1=patches["z0"] + 2), fovs, features=["area"])
    # Text against numbers is named as such; a label such as 'max' stays a plane.
    mixed = stack.astype({"z": object})
    mixed.loc[mixed.position_id == "p0", "z"] = mixed.loc[mixed.position_id == "p0", "z"].map(str)
    with pytest.raises(ValueError, match="text in some rows and a number in others"):
        planes_as_features(mixed, fovs, features=["area"], allow_missing_planes=True)
    with pytest.raises(TypeError, match="True or False"):
        planes_as_features(stack, fovs, features=["area"], allow_missing_planes="yes")


@pytest.mark.parametrize(
    ("arguments", "kind", "message"),
    [
        (
            {"features": []},
            ValueError,
            "features must name at least one feature column to split per plane",
        ),
        (
            {"features": ["area"], "axes": []},
            ValueError,
            "axes must name at least one of ['z', 'c', 'channel_id', 't']",
        ),
        ({"features": ["area", "area"]}, ValueError, "features names 'area' more than once"),
        (
            {"features": ["area"], "axes": ["q"]},
            ValueError,
            "axes must be among ['z', 'c', 'channel_id', 't'] (or 'z0'), not ['q']",
        ),
        (
            {"features": ["area"], "object_col": 3},
            TypeError,
            "object_col must be the name of the column identifying each object",
        ),
        (
            {"features": ["area"], "object_col": "cell"},
            ValueError,
            (
                "objects has no 'cell' column, so objects cannot be matched across planes; "
                "name the column that identifies each object within its field with object_col"
            ),
        ),
        (
            {"features": ["area"], "axes": ["c"]},
            ValueError,
            "objects has no 'c' column to split the features along",
        ),
        ({"features": ["nope"]}, ValueError, "feature 'nope' is not a column of objects"),
        ({"features": ["condition"]}, TypeError, "feature 'condition' must be real numbers"),
        ({"features": ["z"]}, ValueError, "feature 'z' is also an axis or the object identifier"),
    ],
)
def test_planes_as_features_refusals(arguments, kind, message):
    objects, fovs = _four_cell_tables()
    with pytest.raises(kind) as error:
        planes_as_features(objects, fovs, **arguments)
    assert str(error.value) == message


def test_planes_as_features_refuses_a_missing_plane():
    objects, fovs = _four_cell_tables()
    with pytest.raises(ValueError) as error:
        planes_as_features(objects.assign(z=[0, np.nan, 0, 0]), fovs, features=["area"])
    assert str(error.value) == "objects['z'] is missing in some rows, so their plane is unknown"


def _channels(drug: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One cell per condition, DNA always 100 and ACTIN always 5; the drug's channel order."""
    fovs = pd.DataFrame(
        {
            "condition": ["control", "drug"],
            "biological_repeat": ["r1", "r1"],
            "repeat_group": ["r1", "r1"],
            "position_id": ["p1", "p2"],
        }
    )
    rows = [
        {**field, "label_id": 1, "c": c, "channel_id": name, "mean": {"DNA": 100.0}.get(name, 5.0)}
        for field, order in zip(fovs.to_dict("records"), (("DNA", "ACTIN"), drug), strict=True)
        for c, name in enumerate(order)
    ]
    return pd.DataFrame(rows), fovs


def test_channels_in_another_order_are_split_by_name_and_refused_by_number():
    # #776: channel 0 is DNA in the control and ACTIN in the drug condition.
    objects, fovs = _channels(("ACTIN", "DNA"))
    wide, names = planes_as_features(objects, fovs, features=["mean"], axes=["channel_id"])
    assert names == ["mean_ACTIN", "mean_DNA"] and "c" not in wide.columns
    assert wide["mean_DNA"].tolist() == [100.0, 100.0]
    assert wide["mean_ACTIN"].tolist() == [5.0, 5.0]
    validate_input_tables(wide, fovs=fovs, feature_cols=names, observation_unit="cell")
    with pytest.raises(ValueError) as error:
        planes_as_features(objects, fovs, features=["mean"], axes=["c"])
    assert str(error.value) == (
        "channel number c=0 is 'ACTIN' and 'DNA' in different rows (channel_id), so a feature "
        "split by 'c' would compare different channels. Different stains: split by 'channel_id' in "
        f"place of 'c'; {CHANNEL_ONE_STAIN}; {CHANNEL_PER_IMAGE}."
    )
    # Two axes: the plane and the channel's name.
    _, names = planes_as_features(
        objects.assign(z=0), fovs, features=["mean"], axes=["z", "channel_id"]
    )
    assert names == ["mean_z0_ACTIN", "mean_z0_DNA"]


def _refused(objects, fovs, axes, **options):
    """The message of a refused split."""
    with pytest.raises(ValueError) as error:
        planes_as_features(objects, fovs, features=["mean"], axes=axes, **options)
    return str(error.value)


def test_one_stain_under_two_names_follows_the_messages_to_a_result():
    # DNA in one image is dna in the other: both splits refuse, and the messages give the way.
    objects, fovs = _channels(("dna", "ACTIN"))
    objects["mean"] = [100.0, 5.0, 100.0, 5.0]
    assert CHANNEL_ONE_STAIN in _refused(objects, fovs, ["c"])
    by_name = _refused(objects, fovs, ["channel_id"])
    assert "no row at channel_id=" in by_name
    assert by_name.index(CHANNEL_ONE_STAIN) < by_name.index("allow_missing_planes=True")
    one_name = objects.assign(channel_id=objects["channel_id"].replace({"dna": "DNA"}))
    wide, names = planes_as_features(one_name, fovs, features=["mean"], axes=["channel_id"])
    assert names == ["mean_ACTIN", "mean_DNA"]
    assert wide["mean_DNA"].tolist() == [100.0, 100.0] and wide["mean_ACTIN"].tolist() == [5.0, 5.0]


def test_ids_made_per_image_follow_the_messages_to_a_result():
    # Every image numbers its own channels (p1_DNA, p2_DNA) and has them in one order.
    objects, fovs = _channels(("DNA", "ACTIN"))
    objects["channel_id"] = objects["position_id"] + "_" + objects["channel_id"]
    assert CHANNEL_PER_IMAGE in _refused(objects, fovs, ["c"])
    by_name = _refused(objects, fovs, ["channel_id"])
    assert by_name.index(CHANNEL_PER_IMAGE) < by_name.index("allow_missing_planes=True")
    wide, names = planes_as_features(
        objects.drop(columns="channel_id"), fovs, features=["mean"], axes=["c"]
    )
    assert names == ["mean_c0", "mean_c1"]
    assert wide[names].to_numpy().tolist() == [[100.0, 5.0], [100.0, 5.0]]


def test_different_stains_follow_the_message_to_a_result():
    objects, fovs = _channels(("ACTIN", "DNA"))
    assert "Different stains: split by 'channel_id'" in _refused(objects, fovs, ["c"])
    wide, _ = planes_as_features(objects, fovs, features=["mean"], axes=["channel_id"])
    assert wide["mean_DNA"].tolist() == [100.0, 100.0]


def test_a_blank_channel_id_is_refused_like_a_missing_one_when_splitting_by_it():
    objects, fovs = _channels(("DNA", "ACTIN"))
    missing = _refused(
        objects.assign(channel_id=objects["channel_id"].where(objects["c"] == 0)),
        fovs,
        ["channel_id"],
    )
    blank = _refused(
        objects.assign(channel_id=objects["channel_id"].where(objects["c"] == 0, " ")),
        fovs,
        ["channel_id"],
    )
    assert (
        blank
        == missing
        == "objects['channel_id'] is missing in some rows, so their plane is unknown"
    )


def test_a_blank_channel_id_is_a_missing_one_not_a_name():
    objects, fovs = _channels(("DNA", "ACTIN"))
    blank = objects.assign(channel_id=objects["channel_id"].where(objects["c"] == 0, "  "))
    # c=1 is blank in one image and ACTIN in the other: no conflict
    _, names = planes_as_features(blank, fovs, features=["mean"], axes=["c"])
    assert names == ["mean_c0", "mean_c1"]
    mixed = blank.assign(channel_id=blank["channel_id"].where(blank["position_id"] == "p1", ""))
    # a blank next to 'DNA' is no conflict
    planes_as_features(mixed, fovs, features=["mean"], axes=["c"])
    with pytest.raises(ValueError, match="several 'c' values") as error:
        validate_input_tables(blank, fovs=fovs, feature_cols=["mean"], observation_unit="cell")
    assert "axes=('c',)" in str(error.value)  # a blank is no name, so no advice to split by it


def test_channels_in_one_order_still_split_by_number():
    objects, fovs = _channels(("DNA", "ACTIN"))
    wide, names = planes_as_features(objects, fovs, features=["mean"], axes=["c"])
    assert names == ["mean_c0", "mean_c1"]
    assert wide[names].to_numpy().tolist() == [[100.0, 5.0], [100.0, 5.0]]
    # Without channel names, or with a row that has none, nothing contradicts the split.
    unnamed = objects.assign(channel_id=objects["channel_id"].where(objects["c"] == 0))
    for table in (objects.drop(columns="channel_id"), unnamed):
        same, _ = planes_as_features(table, fovs, features=["mean"], axes=["c"])
        assert same[names].equals(wide[names])


def test_a_field_of_several_channels_is_advised_by_channel_name_when_every_row_has_one():
    objects, fovs = _channels(("ACTIN", "DNA"))
    unnamed = objects.assign(channel_id=objects["channel_id"].where(objects["c"] == 0))
    for table, by in ((objects, "channel_id"), (unnamed, "c")):
        with pytest.raises(ValueError, match="several 'c' values") as error:
            validate_input_tables(table, fovs=fovs, feature_cols=["mean"], observation_unit="cell")
        assert f"axes=('{by}',)" in str(error.value)
        assert f"objects[objects['{by}'] == ...]" in str(error.value)


def test_two_features_per_plane_never_share_a_name():
    objects, fovs = _channels(("ACTIN", "DNA"))
    objects["channel_id"] = objects["channel_id"].replace("ACTIN", "x_DNA")
    objects["mean_x"] = objects["mean"]
    with pytest.raises(ValueError, match="would both be named 'mean_x_DNA'; rename a feature"):
        planes_as_features(objects, fovs, features=["mean", "mean_x"], axes=["channel_id"])
