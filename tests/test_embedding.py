"""Tests of ``embedding``: the PCA and its loadings."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from morphocoverage.embedding import (
    _sample,
    _standardised,
    axis_correlations,
    embed,
    least_of_each,
)
from morphocoverage.workflows import _html_maps


def test_a_mostly_zero_column_does_not_outweigh_the_others():
    # Audit B, finding 6: just under half the values at 0, a tiny MAD, a variance of 830,000.
    rng = np.random.default_rng(0)
    relu = np.abs(rng.normal(size=2000))
    relu[:980] = 0.0
    normal = rng.normal(size=2000)
    z, _ = _standardised(np.column_stack([relu, normal]))
    assert z[:, 0].var() <= 16
    # A column with an ordinary MAD is scaled by it as before.
    mad = 1.4826 * np.median(np.abs(normal - np.median(normal)))
    np.testing.assert_allclose(z[:, 1], (normal - np.median(normal)) / mad)


def _shared_axis_tables(conditions=("ctrl", "drug")):
    """``a`` and ``b`` share one strong axis, ``e`` and ``g`` are noise, ``flat`` is constant."""
    rng = np.random.default_rng(1)
    n = 240
    shared = rng.normal(0, 1, n)
    objects = pd.DataFrame(
        {
            "condition": np.repeat(conditions, n // 2),
            "biological_repeat": "r1",
            "image_file": [f"f{i // 10}.tif" for i in range(n)],
            "a": shared + rng.normal(0, 0.1, n),
            "b": -shared + rng.normal(0, 0.1, n),
            "e": rng.normal(0, 1, n),
            "g": rng.normal(0, 1, n),
            "flat": 1.0,
        }
    )
    return objects, objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()


def _pca_caption(objects, fovs, top=(), held=""):
    embedding = embed(objects, fovs, features=["a", "b", "e", "g", "flat"], top=top, umap=False)
    return _html_maps._set(embedding, "pc", {"ctrl": 0, "drug": 1}, "raw", held=held)[
        "caption"
    ], embedding


def test_75_each_axis_names_its_strongest_loadings_and_the_arrows_their_kind():
    caption, embedding = _pca_caption(*_shared_axis_tables())
    head, pc1, pc2 = caption.split("\n")
    assert "arrows: the 4 largest loadings." in head
    assert pc1.startswith("PC1, strongest loadings: ") and pc2.startswith("PC2, strongest")
    assert pc1.endswith("a feature with + is higher to the right.")
    assert pc2.endswith("a feature with + is higher towards the top.")
    named = [part.split()[0] for part in pc1.split(": ")[1].split(";")[0].split(", ")]
    assert named[:2] in (["a", "b"], ["b", "a"]) and len(named) == 3
    assert "flat" not in caption
    # Signs as drawn: a and b on opposite sides of PC1, as in the loadings.
    loadings = embedding.loadings.set_index("feature")
    assert f"a {loadings.at['a', 'pc1']:+.2f}" in pc1 and f"b {loadings.at['b', 'pc1']:+.2f}" in pc1
    ranked, _ = _pca_caption(
        *_shared_axis_tables(), top=("e",), held="The groups were judged on 3 PCs."
    )
    assert "of the variance; arrows: the loadings of the features ranked first" in ranked
    assert ranked.split("\n")[1:] == [
        pc1,
        pc2,
        "The groups were judged on 3 PCs.",
    ]  # the ranking does not change the loadings


def test_75_the_condition_labels_do_not_change_the_loadings():
    caption, _ = _pca_caption(*_shared_axis_tables())
    relabelled, _ = _pca_caption(*_shared_axis_tables(("drug", "ctrl")))
    assert caption == relabelled


class _RecordingUMAP:
    """Stands in for ``umap.UMAP``: keeps the keyword arguments it was built with."""

    calls: ClassVar[list[dict]] = []

    def __init__(self, **kwargs):
        type(self).calls.append(kwargs)

    def fit_transform(self, z):
        return np.zeros((len(z), type(self).calls[-1]["n_components"]))


def test_umap_is_built_with_compatibility_layout_explicitly(monkeypatch):
    """umap-learn 0.6 plans to change the default of ``compatibility_layout``; the layout must
    not depend on the installed version, so the argument is always passed, as True (today's
    layout)."""
    import umap

    from morphocoverage.sampling_unit.populations import _embedding

    _RecordingUMAP.calls = []
    monkeypatch.setattr(umap, "UMAP", _RecordingUMAP)
    objects, fovs = _shared_axis_tables()
    embed(objects, fovs, features=["a", "b", "e", "g"], max_points=100)
    _embedding(np.random.default_rng(0).normal(size=(60, 4)), 0)
    assert len(_RecordingUMAP.calls) == 2  # the maps' UMAP and the populations' UMAP
    for kwargs in _RecordingUMAP.calls:
        assert "compatibility_layout" in kwargs
        assert kwargs["compatibility_layout"] is True


def test_the_settings_record_the_umap_layout():
    """The layout changes the coordinates, so the run's settings say which one made them."""
    objects, fovs = _shared_axis_tables()
    embedding = embed(objects, fovs, features=["a", "b", "e", "g"], max_points=100)
    assert embedding.settings["compatibility_layout"] is True
    without_umap = embed(objects, fovs, features=["a", "b", "e", "g"], umap=False)
    assert without_umap.settings["compatibility_layout"] is True


@pytest.mark.parametrize("conditions", [11, 199, 200, 201, 250, 384])
def test_a_sampled_map_keeps_the_rare_conditions(conditions):
    """At 200 and 250 conditions of 200,000 points, a rare one kept 195 and 186 of its 1,200; then
    1,000, and a large control no more: 0.5% of it."""
    sizes = np.array([120] * (conditions - 10) + [10_000] * 10)
    given = np.repeat(np.arange(conditions), sizes)
    index = _sample(given, 20_000, np.random.default_rng(0), 100)
    held = np.bincount(given[index], minlength=conditions)
    least = least_of_each(conditions, 20_000, 100)
    assert least == (100 if conditions <= 100 else 20_000 // (2 * conditions))
    assert held.min() >= least and len(set(index)) == len(index)
    assert abs(len(index) - 20_000) <= conditions / 2
    # The large ones, whose share is more, have the same share, and half of the places or more.
    assert np.ptp(held[-10:]) <= 1 and held[-10:].sum() >= 0.44 * 20_000


def test_a_large_control_among_many_conditions_keeps_its_share():
    given = np.repeat(np.arange(384), [20_000] + [250] * 383)
    held = np.bincount(given[_sample(given, 20_000, np.random.default_rng(0), 100)])
    assert held[0] / 20_000 == pytest.approx(held[1:].mean() / 250, abs=0.01)


def test_the_map_keeps_a_rare_condition_and_its_settings_say_how_many():
    rng, field = np.random.default_rng(0), np.r_[np.arange(2000) % 8, 8 + np.arange(40) % 4]
    objects = pd.DataFrame(rng.normal(size=(2040, 3)), columns=["f0", "f1", "f2"]).assign(
        condition=np.where(field < 8, "ctrl", "rare"), image_file=[f"{f}.tif" for f in field]
    )
    fovs = objects[["condition", "image_file"]].drop_duplicates()
    made = embed(
        objects, fovs, features=["f0", "f1", "f2"], max_points=100, observation_unit="cell"
    )
    shown = made.points[made.points["umap1"].notna()]["condition"].value_counts()
    assert shown.to_dict() == {"ctrl": 75, "rare": 25}  # by its share, 2
    assert made.settings["least_of_each"] == 25


def test_a_sampled_map_keeps_the_shares_of_conditions_that_are_not_rare():
    given = np.repeat(["ctrl", "drug", "rare", "one"], [50_000, 20_000, 1_500, 1])
    held = pd.Series(given[_sample(given, 10_000, np.random.default_rng(0), 1000)]).value_counts()
    assert held["one"] == 1 and held["rare"] == 1000
    assert held["ctrl"] / held["drug"] == pytest.approx(2.5, abs=0.01)
    every = _sample(given, 100_000, np.random.default_rng(0), 1000)
    assert len(every) == len(given)  # as they are when all fit


def test_features_given_as_text_are_not_read_letter_by_letter():
    """``features="xy"`` mapped the columns ``x`` and ``y`` (#222)."""
    objects, fovs = _shared_axis_tables()
    objects = objects.assign(x=1.0, y=2.0, xy=3.0)
    with pytest.raises((TypeError, ValueError), match="not a string"):
        embed(objects, fovs, features="xy")


def test_many_small_conditions_never_take_a_sample_past_its_limit():
    # 9 conditions of one cell and one of 10,000 gave 19 points for a limit of 10 (#173).
    names = np.array([f"c{i}" for i in range(9)] + ["large"] * 10_000)
    picked = _sample(names, 10, np.random.default_rng(0))
    assert len(picked) == 10 and len(set(names[picked])) == 10
    with pytest.raises(ValueError, match="fewer than the 10 conditions"):
        _sample(names, 9, np.random.default_rng(0))


def test_the_named_features_go_with_an_axis_within_each_repeat_only():
    rng = np.random.default_rng(0)
    axis, repeat = rng.normal(size=400), np.repeat(["r1", "r2"], 200)
    batch = np.where(repeat == "r1", 0.0, 9.0)
    points = pd.DataFrame({"biological_repeat": repeat, "pc1": axis + batch, "pc2": -axis})
    points["z:same"] = np.exp(axis)  # its order, not its values
    points["z:batch"] = batch + rng.normal(size=400)  # with PC1 between the repeats only
    points["z:flat"] = 1.0
    points.loc[:9, "z:same"] = np.nan  # a point without a value is left out
    found = axis_correlations(points, ["same", "batch", "flat"])
    assert found.loc["same"].tolist() == pytest.approx([1.0, -1.0], abs=1e-3)
    assert abs(found.loc["batch", "pc1"]) < 0.15 and points["pc1"].corr(points["z:batch"]) > 0.9
    assert found.loc["flat"].tolist() == [0.0, 0.0]
