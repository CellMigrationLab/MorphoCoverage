"""The maps of every feature space, computed (private; ``_html_maps``): the PCAs first, then the
UMAPs, the long step, beside each other when the report has worker processes.
Each UMAP is seeded on its own, so its coordinates never depend on the process or the order.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ..embedding import (
    MIN_FEATURES,
    Embedding,
    TooFewFeatures,
    UmapPoints,
    embed,
    map_key,
    map_made,
    with_umap,
)
from ..feature_tables import COMBINED
from ._feature_space import space_names
from ._html_map_text import view_named
from ._missing_features import read_together
from ._population_spaces import space_words

# The most UMAPs run at once: each process holds umap-learn and numba (about 0.4 GB
# for 5,000 observations, 0.5 GB for 50,000 and 1.4 GB for 200,000, with 10 features).
UMAPS_BESIDE = 4
# The rows of a map's points a UMAP placed, and their coordinates.
Placed = tuple[np.ndarray, np.ndarray]


def _maps(
    setup: Any,
    tables: dict[str, pd.DataFrame],
    fovs: pd.DataFrame,
    top: Any,
    carry: list[str],
) -> tuple[dict[str, dict[str, Embedding]], dict[tuple[str, str], UmapPoints]]:
    """By values, each feature space's map before its UMAP (``space_names``; one with at least
    ``MIN_FEATURES`` features that vary, in the raw values and in those shown), and the points
    each UMAP places, by values and space (``_with_umaps`` puts them in). An other table is
    never divided by a control: its map is computed once."""
    setup = read_together(setup)  # without the features often missing (owner, 2026-12-22)
    spaces = space_names(setup)
    several = len(spaces) > 1
    own = set(setup.feature_tables or {})
    # Without named features the combined space is the tables' alone: centred, it is
    # the populations' combined space (audit 8, seed 15).
    centred = own | ({COMBINED.capitalize()} if not setup.columns else set())
    maps: dict[str, dict[str, Embedding]] = {}
    placed: dict[tuple[str, str], UmapPoints] = {}
    for values, table in tables.items():
        maps[values] = {}
        for name, (columns, blocks) in spaces.items():
            if len(columns) < MIN_FEATURES or (values == "centred" and name not in centred):
                continue
            if values != "raw" and name not in maps["raw"]:
                continue
            if name in own and values == "normalised":
                maps[values][name] = maps["raw"][name]
                continue
            with suppress(TooFewFeatures):  # fallback: no map; the page says which and why
                maps[values][name] = embed(
                    table,
                    fovs,
                    features=columns,
                    top=top,
                    carry=carry,
                    random_state=setup.random_state,
                    blocks=blocks,
                    standardised=list(setup.columns) if several else None,
                    umap=partial(_later, placed, (values, name)),
                    **setup.common,
                )
    return maps, placed


def _later(
    placed: dict[tuple[str, str], UmapPoints], key: tuple[str, str], points: UmapPoints
) -> np.ndarray:
    """No coordinates yet: ``points`` are kept in ``placed`` for ``started_umaps``."""
    placed[key] = points
    return np.full((len(points.index), 2), np.nan)


def _coordinates(points: list[UmapPoints]) -> list[np.ndarray]:
    """The UMAPs of ``points``, one after the other: one piece of the work."""
    return [each.coordinates() for each in points]


def started_umaps(
    placed: dict[tuple[str, str], UmapPoints], start: Callable[..., Any], workers: int
) -> Callable[[], dict[tuple[str, str], Placed]]:
    """The UMAPs of ``placed`` under way (``start``, ``_parallel.work_beside``); how to wait
    for them. With fewer than ``UMAPS_BESIDE`` workers each is a piece of its own, so that the
    worker that joins once this process only waits takes its part; with more, they are in
    ``UMAPS_BESIDE`` shares, so that no more run at once. A map the groups were searched on is
    there already (``embedding.map_made``)."""
    made = {key: map_made(points) for key, points in placed.items()}
    known = {key: (placed[key].index, found) for key, found in made.items() if found is not None}
    keys = [key for key in placed if key not in known]
    pieces = len(keys) if workers < UMAPS_BESIDE else min(UMAPS_BESIDE, len(keys))
    shares = [keys[i::pieces] for i in range(pieces)]
    under_way = [start(_coordinates, [placed[key] for key in share]) for share in shares]
    return lambda: (
        known
        | {
            key: (placed[key].index, coordinates)
            for share, wait in zip(shares, under_way, strict=True)
            for key, coordinates in zip(share, wait(), strict=True)
        }
    )


def searched_on(found: Any, placed: dict[tuple[str, str], UmapPoints]) -> dict[str, str]:
    """Each feature space the groups (``found``, the report's) were searched in, and the view of
    the values whose map (one of ``placed``) was searched, by what to press for it (``view_named``);
    ``""`` when the page does not show that map. Empty when none was searched."""
    settings = {} if found is None else found.populations.settings
    spaces = settings.get("spaces") or {"": settings}
    searched = {name: own["map"] for name, own in spaces.items() if own.get("map")}
    shown = {map_key(points): key for key, points in placed.items()} if searched else {}
    views = {name: shown[key][0] if key in shown else "" for name, key in searched.items()}
    methods = {values for values, _ in placed} - {"raw"}
    return {space_words(n): v and view_named(v, len(methods)) for n, v in views.items()}


def _with_umaps(
    setup: Any,
    maps: dict[str, dict[str, Embedding]],
    found: dict[tuple[str, str], Placed],
) -> dict[str, dict[str, Embedding]]:
    """``_maps`` with its UMAPs (``found``), an other table's normalised map being its raw
    one; values with no map of their own are left out, so ``{}`` when no space has one. The
    named features' standardised values ride on every map, for colouring it."""
    own = set(setup.feature_tables or {})
    for (values, name), placed in found.items():
        maps[values][name] = with_umap(maps[values][name], *placed)
    for name in own & set(maps.get("normalised", ())):
        maps["normalised"][name] = maps["raw"][name]
    # A normalised view of the other tables alone is the raw one.
    maps = {v: m for v, m in maps.items() if (set(m) - own if v == "normalised" else m)}
    _carry_explained(maps, own)
    return maps


def _carry_explained(maps: dict[str, dict[str, Embedding]], own: set[str]) -> None:
    """On each other table's map, the named features' standardised values of the
    first map of its values (the raw one's for the centred maps), in place."""
    for values, view in maps.items():
        source = maps["raw"] if values == "centred" else view
        first = next(iter(source.values())).points.set_index("observation")
        explained = [c for c in first.columns if c.startswith("z:")]
        for name, embedding in view.items():
            # fallback: the explained columns are present only in some maps
            points = embedding.points.drop(columns=explained, errors="ignore")
            if name in own:
                view[name] = replace(
                    embedding, points=points.join(first[explained], on="observation")
                )
