"""Tests of ``plots_embedding``: the PCA and UMAP figures."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from morphocoverage._palette import COLOURS
from morphocoverage.plots_embedding import _spread_labels


def test_labels_of_arrows_ending_together_are_moved_apart():
    """A7: arrows of duplicated features end at one point; their labels must not overprint."""
    spots = _spread_labels(
        [(x, y, 4.0, 0.5) for x, y in ((1.0, 1.0), (1.0, 1.0), (1.0, 1.01), (-5.0, 3.0))]
    )
    near = [s for s in spots if s[0] == 1.0]
    ys = sorted(y for _, y in near)
    assert all(b - a >= 0.05 * 10.0 - 1e-9 for a, b in pairwise(ys))
    assert (-5.0, 3.0) in spots  # a label elsewhere stays where it was


def _embedding(loadings: dict[str, tuple[float, float]]):
    import pandas as pd

    from morphocoverage.embedding import Embedding

    rng = np.random.default_rng(0)
    points = pd.DataFrame(
        {
            "condition": ["a"] * 30 + ["b"] * 30,
            "pc1": rng.normal(0, 3, 60),
            "pc2": rng.normal(0, 3, 60),
            "umap1": np.nan,
            "umap2": np.nan,
        }
    )
    frame = pd.DataFrame(
        [{"feature": f, "pc1": x, "pc2": y, "top": True} for f, (x, y) in loadings.items()]
    )
    return Embedding(points, frame, (0.5, 0.3), {"features": list(loadings)})


def _labels_and_tips(loadings: dict[str, tuple[float, float]]):
    """Each drawn label's anchor and each arrow's tip, from the PCA figure itself."""
    from matplotlib.text import Annotation

    from morphocoverage.plots_embedding import embedding_figures

    [ax] = embedding_figures(_embedding(loadings))["pca"].axes
    tips = [t.xy for t in ax.texts if isinstance(t, Annotation)]
    labels = {
        t.get_text(): (t.get_position(), t.get_horizontalalignment())
        for t in ax.texts
        if not isinstance(t, Annotation) and t.get_text() in loadings
    }
    return labels, tips


def _along(tips: list, x: float, y: float) -> list:
    """The arrow tips pointing along the loading ``(x, y)``."""
    return [t for t in tips if math.isclose(math.atan2(t[1], t[0]), math.atan2(y, x))]


def test_each_loading_label_stays_beside_its_own_arrow():
    """#557: the labels were placed in the order of their height, the names in the loadings'
    order, so a name could sit at another feature's arrow."""
    loadings = {"geneA": (2.0, 3.0), "geneB": (-4.0, -2.0), "geneC": (1.0, 0.0)}
    labels, tips = _labels_and_tips(loadings)
    assert set(labels) == set(loadings) and len(tips) == 3
    for feature, (lx, ly) in loadings.items():
        [tip] = _along(tips, lx, ly)
        (x, y), ha = labels[feature]
        assert (x, y) == (tip[0] * 1.06, tip[1] * 1.06)  # nothing collides: at its own tip
        assert ha == ("left" if lx >= 0 else "right")
        # The nearest arrow tip to the label is its own.
        assert min(tips, key=lambda t: math.dist(t, (x, y))) == tip


def test_labels_of_arrows_ending_together_keep_their_own_arrow():
    # Coincident loadings in shuffled order: the labels move apart vertically, never across.
    loadings = {"z": (-1.0, 0.5), "dup1": (2.0, 1.0), "dup2": (2.0, 1.0), "w": (0.5, -3.0)}
    labels, tips = _labels_and_tips(loadings)
    for feature in ("z", "w"):
        [tip] = _along(tips, *loadings[feature])
        assert labels[feature][0] == (tip[0] * 1.06, tip[1] * 1.06)
    tip = _along(tips, *loadings["dup1"])[0]
    (x1, y1), _ = labels["dup1"]
    (x2, y2), _ = labels["dup2"]
    assert x1 == x2 == tip[0] * 1.06 and y1 != y2
    assert math.isclose((y1 + y2) / 2, tip[1] * 1.06)  # above and below the tip


def _by_group(names, index=None):
    """The map's legend and points per colour, with one of ``names`` for each observation."""
    import pandas as pd

    from morphocoverage.plots_embedding import embedding_figures

    embedding = _embedding({"area": (1.0, 0.0)})
    embedding = replace(embedding, points=embedding.points.assign(observation=range(100, 160)))
    groups = pd.Series(names, index=range(100, 160) if index is None else index, dtype=object)
    [ax] = embedding_figures(embedding, groups=groups)["pca"].axes
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    return embedding.points, legend, [c.get_offsets().data for c in ax.collections]


def test_the_maps_are_coloured_by_group_and_no_condition_is_named():
    names = ["G1"] * 5 + ["P1"] * 50 + [None] * 5
    points, legend, drawn = _by_group(names)
    assert legend == ["in no group (5)", "P1 (50)", "G1 (5)"]  # grey under, then the largest
    places = points[["pc1", "pc2"]].to_numpy()
    for (first, last), offsets in zip([(55, 60), (5, 55), (0, 5)], drawn, strict=True):
        np.testing.assert_allclose(offsets, places[first:last])
    assert _by_group(["P1"] * 60)[1] == ["P1 (60)"]


def test_groups_are_matched_by_observation_not_by_position():
    names = ["G1"] * 5 + ["P1"] * 55
    _, _, drawn = _by_group(names)
    _, _, shuffled = _by_group(names[::-1], index=range(159, 99, -1))
    for one, other in zip(drawn, shuffled, strict=True):
        np.testing.assert_allclose(one, other)


@pytest.mark.parametrize(
    ("index", "words"), [([100] * 60, "do not repeat"), (range(60), "lacks 60 observations")]
)
def test_groups_of_another_table_are_refused(index, words):
    with pytest.raises(ValueError, match=words):
        _by_group(["P1"] * 60, index=index)


def test_groups_past_the_palette_share_the_grey_entry():
    names = [f"G{i:02d}" for i in range(15) for _ in range(4)]
    legend = _by_group(names)[1]
    extra = 15 - len(COLOURS)
    assert legend[0] == f"in no group or in {extra} smaller groups ({4 * extra})"
    assert len(legend) == len(COLOURS) + 1
