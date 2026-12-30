"""The weight of each feature table in the combined space (owner, 30 December 2026): the named
features one half, the image models together the other half, in every analysis that reads it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from morphocoverage import embedding, separation
from morphocoverage._table_weights import Tables, mfa_weights
from morphocoverage.sampling_unit import _condition_similarity, populations
from morphocoverage.workflows import Setup, _similarity
from morphocoverage.workflows._feature_space import separation_in_report, space, weight_words
from morphocoverage.workflows._html_map_spaces import _maps
from morphocoverage.workflows._population_spaces import populations_in_spaces

NAMED = ("area", "shape", "length")


def _data(models: int) -> tuple[pd.DataFrame, pd.DataFrame, Setup]:
    """3 conditions, 3 repeats, 4 fields of 10 cells; 3 named features and ``models`` image
    models of 8 correlated columns."""
    rng = np.random.default_rng(7)
    rows = [
        {
            "condition": condition,
            "biological_repeat": f"r{repeat}",
            "repeat_group": f"r{repeat}",
            "position_id": f"{condition}{repeat}_{field}",
        }
        for condition in ("ctrl", "a", "b")
        for repeat in range(3)
        for field in range(4)
        for _ in range(10)
    ]
    objects = pd.DataFrame(rows)
    fovs = objects.drop_duplicates().reset_index(drop=True)
    tables = {f"model{m}": tuple(f"m{m}_{i}" for i in range(8)) for m in range(models)}
    n = len(objects)
    parts = [pd.DataFrame(rng.normal(size=(n, 3)), columns=list(NAMED))]
    for columns in tables.values():
        shared = rng.normal(size=(n, 1))
        parts.append(pd.DataFrame(shared + rng.normal(size=(n, 8)), columns=list(columns)))
    setup = Setup(
        readout="area",
        features=NAMED,
        control={"condition": "ctrl"},
        observation_unit="cell",
        feature_tables=tables,
    )
    return pd.concat([objects, *parts], axis=1), fovs, setup


def _first_axis(z: np.ndarray) -> float:
    """The variance of the first axis of ``z``."""
    singular = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    return float(singular[0] ** 2 / (len(z) - 1))


def _sides(z: np.ndarray, columns: list[str], tables: Tables) -> dict[bool, float]:
    """The variances of the first axes of the weighted tables, added up on each side."""
    weighted = z * mfa_weights(z, columns, tables)
    found = {True: 0.0, False: 0.0}
    for name, held in tables.items():
        found[name in tables.named] += _first_axis(weighted[:, [columns.index(c) for c in held]])
    return found


@pytest.mark.parametrize("models", [1, 2, 3])
def test_the_named_features_count_for_one_half_whatever_the_number_of_models(models):
    objects, _, setup = _data(models)
    columns, tables = space(setup)
    z = objects[columns].to_numpy()
    assert _sides(z, columns, tables) == pytest.approx({True: 1.0, False: 1.0})


def test_several_named_tables_share_their_half():
    objects, _, setup = _data(2)
    columns, tables = space(setup)
    tables = Tables(
        {"shape": NAMED[:2], "size": NAMED[2:], **setup.feature_tables}, named=("shape", "size")
    )
    assert tables.sharing() == dict.fromkeys(tables, 2)
    z = objects[columns].to_numpy()
    assert _sides(z, columns, tables) == pytest.approx({True: 1.0, False: 1.0})


def test_one_model_or_one_side_keeps_the_numbers_it_had():
    # MFA alone, as before: sqrt(n - 1) over the first singular value of each table.
    objects, _, setup = _data(3)
    tables = space(setup)[1]
    models = dict(setup.feature_tables)
    one = {"named features": NAMED, "model0": models["model0"]}
    for held, named in ((one, ("named features",)), (models, ()), (tables, tables)):
        columns = [c for block in held.values() for c in block]
        z = objects[columns].to_numpy()
        expected = []
        for block in held.values():
            part = objects[list(block)].to_numpy()
            top = np.linalg.svd(part - part.mean(axis=0), compute_uv=False)[0]
            expected += [np.sqrt(len(z) - 1) / top] * len(block)
        found = mfa_weights(z, columns, Tables(held, named=named))
        np.testing.assert_array_equal(found, expected)


def test_a_table_that_holds_no_column_takes_no_share():
    tables = Tables({"named": ("a",), "x": ("b",), "gone": ("c",)}, named=("named",))
    assert tables.placed({"a": 0, "b": 1}).sharing() == {"named": 1, "x": 1}
    assert tables.placed({"b": 1, "c": 2}).sharing() == {"x": 1, "gone": 1}


@pytest.mark.parametrize("models", [1, 2, 3])
def test_the_maps_the_neighbours_the_groups_and_the_similarity_agree(models, monkeypatch):
    """Each reads the combined space with the named features at one half."""
    objects, fovs, setup = _data(models)
    combined, seen = embedding.combined, {}

    def read(where: str):
        def kept(z, features, weights=None, blocks=None):
            if set(features) == set(space(setup)[0]):
                found = combined(z, features, weights, blocks)
                seen[where] = pd.DataFrame(found, columns=features)
            return combined(z, features, weights, blocks)

        return kept

    for where, module in (("maps", embedding), ("neighbours", separation), ("groups", populations)):
        monkeypatch.setattr(module, "combined", read(where))
    _maps(setup, {"raw": objects}, fovs, (), [])
    separation_in_report(objects, fovs, setup)
    populations_in_spaces(objects, fovs, setup)
    assert list(seen) == ["maps", "neighbours", "groups"]
    columns, tables = space(setup)
    for z in seen.values():
        np.testing.assert_allclose(z[columns], seen["maps"][columns])
        half = [
            sum(_first_axis(z[list(c)].to_numpy()) for n, c in tables.items() if named(n))
            for named in (tables.named.__contains__, lambda n: n not in tables.named)
        ]
        assert half == pytest.approx([1.0, 1.0])
    # The similarity groups the features that say the same first; its weights add up to 1.
    weights, weigh = [], _condition_similarity.feature_weights

    def weighed(z, given, seed=0):
        weights.append((given, weigh(z, given, seed)[0]))
        return weigh(z, given, seed)

    monkeypatch.setattr(_condition_similarity, "feature_weights", weighed)
    _similarity.similarity_in_report(objects, fovs, setup, None, None)
    given, found = next((t, w) for t, w in weights if len(t) == models + 1)
    share = {name: found[list(held)].sum() for name, held in given.items()}
    assert share.pop("named features") == pytest.approx(0.5)
    assert list(share.values()) == pytest.approx([0.5 / models] * models)


@pytest.mark.parametrize(
    ("models", "said"),
    [
        (0, ""),
        (1, "the named features count for one half, model0 for the other half"),
        (
            2,
            "the named features count for one half, the 2 image models together for the other half",
        ),
    ],
)
def test_the_weight_is_said_as_it_is_applied(models, said):
    setup = _data(models)[2]
    assert weight_words(setup) == said


def test_models_alone_are_said_to_have_the_same_weight():
    tables = {"x": ("x0", "x1"), "y": ("y0", "y1")}
    alone = Setup(control={"condition": "ctrl"}, feature_tables=tables)
    assert weight_words(alone) == "each table has the same weight"
