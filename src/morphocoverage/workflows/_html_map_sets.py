"""One map's data for the report page (private; ``_html_maps``): its points in the order they
are drawn, its caption, axis titles and arrows, and what rides on each point (its population,
its label, its standardised values, its identifiers).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._identity import row_keys
from .._wording import count, percent
from ..embedding import Embedding, axis_correlations
from ..metadata import CONDITION_COLUMN
from ..sampling_unit.populations import MAX_COMPONENTS, VARIANCE
from ._html_map_text import combined_words, share_lines
from .answers import overall
from .retrospective import Report

AXES = overall.TEXT.axes

# The column the groups found ride in on the points, and its name when the tables given have a
# column (a feature) of that name.
GROUPS_FOUND = "population"
GROUPS_BESIDE = "population (groups found)"
# What rides on the points: the features, the populations, the label and the groups' column.
Extras = tuple[list[str], list[str], str | None, str]


def _extras(
    points: pd.DataFrame,
    features: list[str],
    populations: list[str],
    label: str | None,
    column: str,
) -> dict[str, Any]:
    """Per point: its population (an index into ``populations``, -1 none; read in ``column``),
    whether it carries the label, its standardised value of each feature (2 decimals), and its
    ``observation`` and ``label_id`` (``obs``, ``lid``), which its hover names (#74)."""
    extra: dict[str, Any] = {"obs": _ids(points["observation"])} if "observation" in points else {}
    if "label_id" in points:
        extra["lid"] = _ids(points["label_id"])
    if populations and column in points:
        index = {name: i for i, name in enumerate(populations)}
        extra["pop"] = [index.get(v, -1) for v in points[column]]
    if label and label in points:
        extra["lab"] = [int(bool(v)) if pd.notna(v) else 0 for v in points[label]]
    # On another table's map, an observation the explainable map left out (a missing value)
    # has none (null): drawn grey when the map is coloured by a feature.
    extra["z"] = {
        f: [round(float(v), 2) if pd.notna(v) else None for v in points[f"z:{f}"]]
        for f in features
        if f"z:{f}" in points
    }
    return extra


def _fields(points: pd.DataFrame, settings: dict[str, Any]) -> dict[str, Any]:
    """The field of each point: its place (``fov``) among the map's distinct fields
    (``fields``), each with the text of every column that names it (``field_cols``) and one
    key that keeps their types, so field ``1`` of two wells, or ``1`` and ``"1"``, stay apart
    (#398)."""
    columns = [
        "field" if c == settings["fov_col"] and "field" in points else c
        for c in settings["fov_key"]
    ]
    keys = row_keys(points, columns)
    place = {key: i for i, key in enumerate(dict.fromkeys(keys))}
    return {
        "fov": [place[key] for key in keys],
        "field_cols": columns,
        "fields": [
            [*(text for text, _ in key), json.dumps([list(part) for part in key])] for key in place
        ],
    }


def _ids(values: pd.Series) -> list[Any]:
    """Identifiers as the page's JSON holds them: a whole number as an int, anything else as
    its text, a missing one as ``None``."""
    ids: list[Any] = []
    for value in values.tolist():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            ids.append(None)
        elif isinstance(value, int | float) and float(value).is_integer():
            ids.append(int(value))
        else:
            ids.append(str(value))
    return ids


# The strongest loadings named under the PCA for each axis (#75).
TOP_LOADINGS = 3
# How strongly an axis goes with the named feature nearest to it, by its rank correlation.
AXIS_WORDS = ((0.7, "strongly"), (0.5, "in part"), (0.0, "weakly"))


def _held(result: Report) -> str:
    """How many PCs hold ``VARIANCE`` of the variance of the declared values, as the
    populations counted them (``populations._components``: on other values than the map's), as a
    line; empty without."""
    found = result.results.get("populations")
    if found is None:
        return ""
    k = found.populations.settings.get("components")
    if not k:
        return ""
    many = f"{k} or more PCs" if k >= MAX_COMPONENTS else count(k, "PC")
    return AXES["groups"].format(
        pcs=many, hold="holds" if k == 1 else "hold", share=percent(VARIANCE)
    )


def _loading_lines(loadings: pd.DataFrame, explained: tuple[float, float]) -> list[str]:
    """One line per shown PC: its ``TOP_LOADINGS`` largest loadings by size, with signs on
    the axis as drawn (a PC that holds no variance is left out)."""
    lines = []
    sides = ((1, explained[0], "to the right"), (2, explained[1], "towards the top"))
    for axis, share, side in sides:
        if share <= 0:
            continue
        column = loadings[f"pc{axis}"]
        strongest = column.abs().sort_values(ascending=False, kind="stable").index
        named = ", ".join(
            f"{loadings.at[i, 'feature']} {column[i]:+z.2f}" for i in strongest[:TOP_LOADINGS]
        )
        lines.append(AXES["loadings"].format(axis=axis, named=named, side=side))
    return lines


def named_lines(points: pd.DataFrame, features: Sequence[str]) -> list[str]:
    """One line per PC of another table's map: the ``TOP_LOADINGS`` named features that go most
    with it, and how strongly (``AXIS_WORDS``); none without named features."""
    features = [f for f in features if f"z:{f}" in points and points[f"z:{f}"].notna().any()]
    if not features:
        return []
    found, lines = axis_correlations(points, features), []
    for axis, side in ((1, "to the right"), (2, "towards the top")):
        column = found[f"pc{axis}"]
        first = column.abs().sort_values(ascending=False, kind="stable").index[:TOP_LOADINGS]
        strength = next(word for least, word in AXIS_WORDS if abs(column[first[0]]) >= least)
        named = ", ".join(f"{f} {column[f]:+.2f}" for f in first)
        lines.append(AXES["named"].format(axis=axis, strength=strength, named=named, side=side))
    return lines


def _set(
    embedding: Embedding,
    method: str,
    order: dict,
    values: str,
    extras: Extras = ([], [], None, GROUPS_FOUND),
    held: str = "",
    line: str = "",
    explainable: Sequence[str] = (),
) -> dict[str, Any] | None:
    """One map's data: its points, caption (with ``line``, how far the conditions separate in
    it, last), axis titles, arrows and what rides on each point (``_extras``); ``explainable``:
    the names of the tables of named features."""
    x, y = (f"{method}1", f"{method}2")
    points = embedding.points.dropna(subset=[x, y])
    # Both maps show the same observations (``MAX_POINTS``).
    if "umap1" in points and points["umap1"].notna().any():
        points = points.dropna(subset=["umap1"])
    if points.empty:
        return None
    points, cond = _drawing_order(points, order)
    fields = _fields(points, embedding.settings)
    named = [c for c in fields["field_cols"] if c != CONDITION_COLUMN]
    labels = [" · ".join(str(v) for v in row if pd.notna(v)) for row in points[named].values]
    n = space_words(embedding.settings, explainable)
    if method == "pc":
        arrows, caption, labels_xy = _pca(embedding, points, n, values)
    else:
        arrows, caption, labels_xy = _umap(embedding.settings, n, values)
    caption = "\n".join(filter(None, [caption, held if method == "pc" else "", line]))
    return {
        "x": [round(float(v), 4) for v in points[x]],
        "y": [round(float(v), 4) for v in points[y]],
        "cond": cond,
        "labels": labels,
        **fields,
        "caption": caption,
        "about": n.replace("standardised ", ""),
        "xlabel": labels_xy[0],
        "ylabel": labels_xy[1],
        "arrows": arrows,
        **_sampled(embedding, len(points)),
        **_extras(points, *extras),
    }


def _sampled(embedding: Embedding, shown: int) -> dict[str, int]:
    """When a map shows fewer than all its observations: how many there are, and the fewest it shows
    of each condition."""
    every = len(embedding.points)
    if shown == every:
        return {}
    return {"all": every, "least": embedding.settings["least_of_each"]}


def _drawing_order(points: pd.DataFrame, order: dict) -> tuple[pd.DataFrame, list[int]]:
    """The points in the order they are drawn and each one's condition (its place in
    ``order``; 0 for all without conditions)."""
    if CONDITION_COLUMN not in points:
        return points, [0] * len(points)
    # The control first, so the conditions are drawn over it.
    points = points.assign(_rank=points[CONDITION_COLUMN].map(order)).sort_values(
        "_rank", kind="stable"
    )
    return points, points["_rank"].astype(int).tolist()


def space_words(settings: dict[str, Any], explainable: Sequence[str] = ()) -> str:
    """What a map is of: its standardised features, or the feature tables combined
    (``explainable``: the names of those of named features)."""
    n = f"{len(settings['features'])} standardised features"
    shares = settings.get("table_shares")
    if shares:  # the combined space of several feature tables (owner, 2026-10-06)
        n = combined_words(settings["table_columns"], explainable)
    return n


def _pca(
    embedding: Embedding, points: pd.DataFrame, n: str, values: str
) -> tuple[list[list[Any]], str, tuple[str, str]]:
    """A PCA map's arrows, caption and axis titles."""
    first, second = embedding.explained
    loadings = embedding.loadings
    shares = embedding.settings.get("table_shares")
    arrows, drawn = _arrows(loadings, points)
    shown = {"first": percent(first), "second": percent(second), "drawn": drawn}
    head = AXES["pca"].format(n=n, values=values, **shown)
    # The combined map: each table's share of each axis, not loadings of a table's
    # columns under arrows of explainable ones (owner, 2026-10-06).
    shown_lines = (
        share_lines(
            {
                name: held
                for name, held in shares.items()
                if embedding.settings["table_columns"][name]
            },
            embedding.explained,
        )
        if shares
        else _loading_lines(loadings, embedding.explained)
    )
    caption = "\n".join([head, *shown_lines])
    return arrows, caption, (f"PC1 ({percent(first)})", f"PC2 ({percent(second)})")


def _shown(loadings: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """The loadings drawn as arrows, and what they are."""
    shown = loadings[loadings["top"]]
    if len(shown):
        return shown, AXES["arrows, ranked"]
    size = np.hypot(loadings["pc1"], loadings["pc2"])
    shown = loadings.loc[size.sort_values(ascending=False).index[:5]]
    return shown, AXES["arrows"].format(n=len(shown))


def drawn_loadings(embedding: Embedding) -> str:
    """What the arrows of a PCA map are."""
    return _shown(embedding.loadings)[1]


def _arrows(loadings: pd.DataFrame, points: pd.DataFrame) -> tuple[list[list[Any]], str]:
    """The PCA's arrows, scaled to the points, and what they draw: the loadings of the
    best-ranked features, or the 5 largest when no feature ranks."""
    shown, drawn = _shown(loadings)
    reach = 0.8 * float(np.nanmax(np.hypot(points["pc1"], points["pc2"])) or 1.0)
    longest = float(np.hypot(shown["pc1"], shown["pc2"]).max()) or 1.0
    arrows = [
        [r.feature, round(r.pc1 / longest * reach, 3), round(r.pc2 / longest * reach, 3)]
        for r in shown.itertuples()
    ]
    return arrows, drawn


def only_features(sets: dict[str, Any], columns: Sequence[Any]) -> None:
    """Leaves out of ``sets``, the maps' data at any depth, the arrows that name no feature of
    ``columns``: a single column of an embedding means nothing to a reader."""
    if "arrows" in sets:
        sets["arrows"] = [a for a in sets["arrows"] if a[0] in set(map(str, columns))]
        return
    for held in sets.values():
        if isinstance(held, dict):
            only_features(held, columns)


def _umap(
    settings: dict[str, Any], n: str, values: str
) -> tuple[list[list[Any]], str, tuple[str, str]]:
    """A UMAP map's arrows (none), caption and axis titles."""
    caption = AXES["umap"].format_map({**settings, "n": n, "values": values})
    return [], caption, ("UMAP 1", "UMAP 2")
