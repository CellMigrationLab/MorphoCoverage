"""The feature tables of one field at a time: a live session on several tables, joined with
``attach_feature_tables(one_field=True)``, decides what a replay of the whole experiment does.

The fields, labels and identity columns are those of a real MorphoFeature export (a golden export
of the Spec fixture ``v03``); its classical and embedding values are made up here, since the
export's test provider writes one feature only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers_morphofeature_exports import KEY, read_export

from morphocoverage import (
    FixedFOVStrategy,
    ObjectiveConfig,
    OnlineSession,
    SamplingObjective,
    ScalarPrecisionStrategy,
    evaluate_acquisition_prefixes,
)
from morphocoverage.feature_tables import attach_feature_tables
from morphocoverage.strategies import SupportNoveltyStrategy
from morphocoverage.transforms import BlockWeights, Chain, RobustStandardize

COLUMNS = ["Cells__area", "round", "shape: round", "late", "d0", "d1", "d2"]
BLOCKS = (("Cells__area", "round"), ("d0", "d1", "d2"))


def _experiment():
    """The export's cells and fields, one field without cells, and two feature tables. ``late``
    has no value in the first field of the acquisition, and ``round`` is a name found twice."""
    objects, fovs, shape = read_export("v03")
    first, empty = fovs.iloc[0][KEY], fovs.iloc[2][KEY]
    kept = ~(objects[KEY] == empty).all(axis=1)
    objects = objects[kept].reset_index(drop=True)
    rng = np.random.default_rng(0)
    objects["round"] = rng.normal(size=len(objects))
    shape = objects[[*KEY, "label_id"]].merge(shape, on=[*KEY, "label_id"], validate="1:1")
    shape["round"] = rng.normal(size=len(shape))
    shape["late"] = rng.normal(size=len(shape))
    shape.loc[(shape[KEY] == first).all(axis=1), "late"] = np.nan
    dino = objects[[*KEY, "label_id"]].copy()
    dino[["d0", "d1", "d2"]] = rng.normal(size=(len(dino), 3))
    return objects, fovs, {"shape": (shape, "explainable"), "DINOv2": dino}


def _of_field(field, objects, tables):
    """The observations and the tables of one field, the tables' rows in another order."""
    rows = {
        name: (table[0] if isinstance(table, tuple) else table) for name, table in tables.items()
    }
    own = {n: t[(t[KEY] == field[KEY]).all(axis=1)].iloc[::-1] for n, t in rows.items()}
    return objects[(objects[KEY] == field[KEY]).all(axis=1)], {
        "shape": (own["shape"], "explainable"),
        "DINOv2": own["DINOv2"],
    }


def _rules():
    weighted = Chain([RobustStandardize(), BlockWeights(BLOCKS, inertia_radius=True)])
    return [
        FixedFOVStrategy(4),
        ScalarPrecisionStrategy("late", 0.5, "fov", "point"),
        ScalarPrecisionStrategy("d1", 0.5, "fov", "point"),
        SupportNoveltyStrategy(2.0, 0.5, 1, weighted, 3, 1),
    ]


def test_a_live_session_on_several_tables_decides_what_the_replay_decides():
    objects, fovs, tables = _experiment()
    fovs = fovs.assign(order=range(len(fovs)))
    whole = attach_feature_tables(objects, fovs, tables)
    objective = ObjectiveConfig(SamplingObjective.POPULATION)
    settings = {"feature_cols": COLUMNS, "objective": objective, "observation_unit": "cell"}
    replay = evaluate_acquisition_prefixes(
        whole.objects,
        fovs,
        strategies=_rules(),
        acquisition_order_col="order",
        incremental=True,
        **settings,
    )
    session = OnlineSession(strategies=_rules(), **settings)
    live = []
    for _, field in fovs.iterrows():
        cells, own = _of_field(field, objects, tables)
        joined = attach_feature_tables(cells, field.to_frame().T, own, one_field=True)
        # The same names and values as in the whole experiment, whatever this field holds.
        assert joined.columns == whole.columns and joined.renamed == whole.renamed
        pd.testing.assert_frame_equal(joined.objects, whole.objects.loc[cells.index])
        live += session.add_fov(joined.objects, field.to_dict())
    told = {(tuple(r.group.values()), r.n_fovs, r.config_id): r for r in live}
    assert len(told) == len(live) == len(replay) == 4 * len(fovs)
    for step in replay:
        expected = step.result.without_timing()
        key = (tuple(expected.group.values()), expected.n_fovs, expected.config_id)
        assert told[key].without_timing() == expected
    novelty = [r for r in live if "novel" in r.strategy]
    assert any(q.value is not None for r in novelty for q in r.evidence.quantities.values())


def test_a_feature_without_a_value_is_refused_unless_the_table_is_one_field():
    objects, fovs, tables = _experiment()
    field = fovs.iloc[0]
    cells, own = _of_field(field, objects, tables)
    row = field.to_frame().T
    with pytest.raises(ValueError, match="columns without a single value: late"):
        attach_feature_tables(cells, row, own)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        joined = attach_feature_tables(cells, row, own, one_field=True)
    assert joined.objects["late"].isna().all()
    assert joined.missing["shape"] == len(cells) and "late" not in joined.constant.get("shape", ())
    # A feature that fails in every field would otherwise show only as a count.
    assert "no value at all in late" in " ".join(joined.lines())
    # One cell without its features is still refused: nothing is filled in.
    short = {"DINOv2": own["DINOv2"].iloc[1:]}
    with pytest.raises(ValueError, match="DINOv2"):
        attach_feature_tables(cells, row, short, one_field=True)


@pytest.mark.parametrize("rows", [None, 0, 2])
def test_one_field_needs_the_one_row_of_that_field(rows):
    objects, fovs, tables = _experiment()
    cells, own = _of_field(fovs.iloc[0], objects, tables)
    table = None if rows is None else fovs.iloc[:rows]
    with pytest.raises(ValueError, match="one row of that field"):
        attach_feature_tables(cells, table, own, one_field=True)


def test_one_field_is_true_or_false():
    objects, fovs, tables = _experiment()
    with pytest.raises(TypeError, match="one_field"):
        attach_feature_tables(objects, fovs, tables, one_field="yes")


def test_the_cells_of_one_field_must_be_of_that_field():
    """Refused by the join, before a live session is given them."""
    objects, fovs, tables = _experiment()
    first, second = (_of_field(fovs.iloc[i], objects, tables) for i in (0, 1))
    row = fovs.iloc[:1]
    both = pd.concat([first[0], second[0]])
    own = {name: _both(first[1][name], second[1][name]) for name in first[1]}
    for cells, given in ((second[0], second[1]), (both, own)):
        with pytest.raises(ValueError, match="holds another field: .* where fovs has"):
            attach_feature_tables(cells, row, given, one_field=True)


def _one_field(**more):
    """Two cells of field 1 and a table of one feature of theirs."""
    cells = pd.DataFrame({"position_id": [1, 1], "label_id": [1, 2], "area": [1.0, 2.0]})
    cells = cells.assign(**more)
    own = cells.drop(columns="area").assign(d0=[0.1, 0.2])
    return cells, {"DINOv2": own}


@pytest.mark.parametrize(
    ("cells", "field"),
    [
        ({"z": [0, 2]}, {"z": 0}),
        ({"z": 0}, {"z": 103.5}),
        ({"t": 0}, {"t": 0.0}),
        ({}, {"z": None}),
    ],
)
def test_a_plane_or_a_stage_height_is_not_another_field(cells, field):
    """The live session accepts these, so the join does."""
    objects, tables = _one_field(**cells)
    fovs = pd.DataFrame({"position_id": [1]}).assign(**field)
    joined = attach_feature_tables(objects, fovs, tables, one_field=True)
    assert len(joined.objects) == 2
    session = OnlineSession(
        strategies=[FixedFOVStrategy(4)],
        feature_cols=["area", "d0"],
        objective=ObjectiveConfig(SamplingObjective.POPULATION),
        observation_unit="slice",
    )
    assert session.add_fov(joined.objects, fovs.to_dict("records")[0])


def test_another_field_is_named_with_both_values():
    objects, tables = _one_field()
    fovs = pd.DataFrame({"position_id": ["1"]})
    with pytest.raises(ValueError, match="position_id 1, where fovs has '1'"):
        attach_feature_tables(objects, fovs, tables, one_field=True)


def test_an_empty_identifier_is_named_with_its_column():
    objects, tables = _one_field(position_id=[1, None])
    with pytest.raises(ValueError, match=r"no 'position_id' in 1 row \(row 1\)"):
        attach_feature_tables(objects, pd.DataFrame({"position_id": [1]}), tables, one_field=True)
    objects, tables = _one_field()
    fovs = pd.DataFrame({"position_id": [1], "condition": [None]})
    objects["condition"] = "A"
    tables["DINOv2"]["condition"] = "A"
    with pytest.raises(ValueError, match="the row of fovs has no condition"):
        attach_feature_tables(objects, fovs, tables, one_field=True)


def _both(one, two):
    """A feature table of two fields, its tag kept."""
    if isinstance(one, tuple):
        return pd.concat([one[0], two[0]]), one[1]
    return pd.concat([one, two])
