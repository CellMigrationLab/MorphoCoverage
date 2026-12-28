"""Are there distinct groups of cells? Groups of observations that cluster on all the
features.

A rare phenotype is a group of cells that sit together when every declared feature is
considered, whichever condition they come from (owner, 2026-10-02): the groups are found
first, on the cells of every condition pooled, and whether a condition is enriched in one is
asked after (``workflows/_populations``, with the paired test across repeats).

``find_populations`` standardises the features robustly (median and MAD, as ``embed``
does), embeds them with UMAP in ``MAP_COMPONENTS`` dimensions (``min_dist`` 0, as
umap-learn advises for clustering) and clusters the embedding with HDBSCAN (scikit-learn):
dense groups of any shape, the observations between them left unassigned. A cluster needs
at least ``min_cells`` of the observations clustered (default ``MIN_SHARE`` of them, and
never fewer than ``MIN_CELLS``). Above ``max_points`` observations, both run on a seeded
sample of the same share of every condition, and every other observation takes the cluster
of its nearest sampled neighbour (on the principal components holding ``VARIANCE`` of the
variance).

UMAP evens out density, so a cluster on it is a candidate, judged on all the standardised
features:

- the **main** population (``P1``), when one cluster holds more than ``MAIN_SHARE`` of the
  observations: the rest of the cells, listed when a group is found;
- a **group** (``G1``, ``G2``, ...): every other cluster. Exploratory (owner, 28 December 2026):
  none is rejected, since a group is where a hypothesis starts. Its ``purity`` says how far it
  stands apart: the share of its observations' ``NEIGHBOURS`` nearest neighbours that are in it
  too, observations tied at the last distance sharing the places left. From ``CLEAR`` it stands
  clearly apart (``clear``), with ``CLEAR_FEATURES`` features or more that vary: with fewer, a
  slice of data without any group reaches ``CLEAR`` too
  (``data/simulations/group_free.py``). Below, it can be a part of a continuum.

HDBSCAN must cut its points into two clusters or none, so data without any group are cut into
many. ``one_cloud`` (in ``settings``) says when they may be such data: no group reaches
``CLEAR``, on any number of features, and HDBSCAN allowed to answer one cluster
(``allow_single_cluster``) finds no group on the same map. It changes no group: it is read for the
answer only, since it also misses faint groups.

The map, the clusters and the purity read the first ``DIRECTIONS`` principal components: on all
of the hundreds of columns of an embedding, their noise hides small groups.

Whether a group is a separate state or the end of a continuum is not decided here: no test
of a gap of low density told the two apart reliably at the sizes of an experiment (owner,
2026-10-02, after one along the line between the centres and one along a held-out
discriminant both missed groups a UMAP shows apart). It is for the user to validate on the
images; each group comes with the simplest rule on the features that picks out its cells
(``_population_rule``: at most two thresholds fitted on every cell, and how well the procedure
that fits them does refitted with whole fields held out), to label it and study it as a rare
phenotype.

Each is reported with its share of the observations, the fields and biological repeats it
is seen in, the share of its observations in its largest field and repeat (``largest_field``,
``largest_repeat``: a group living mostly in one may be its artefact) and, with a
``technical_repeat`` column, the technical repeats it is seen in (owner, 2026-10-05), the features
that set it apart from the other observations (Cohen's d), its ``purity`` and its rule.
Observations with a missing value are left out, counted.

A description, not a test: the clusters depend on the features declared and on the
standardisation, and a group seen in one field only may be one image's artefact (its
fields are listed so they can be opened).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._checks import as_count, check_seed
from .._frozen import owned
from .._identity import canonical_row_codes, one_label_each, row_keys
from ..embedding import COMPATIBILITY_LAYOUT, _sample, _standardised, _umap, combined
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN, column_names
from ..schema import ValidatedInput, fov_positions, validate_input_tables
from ..separation import TIE, tied_count
from ..statistics import cohen_d
from ._population_rule import Rule, population_rule

VARIANCE = 0.9
MAX_COMPONENTS = 10
MIN_SHARE = 0.005
MIN_CELLS = 15
MAX_POINTS = 20000
# The features named as setting a population apart, the largest |d| first.
DEFINING = 3
# The embedding clustered: this many UMAP dimensions.
MAP_COMPONENTS = 5
# A cluster holding more than this share is the main population, the rest of the cells.
MAIN_SHARE = 0.5
# A group: this share of its observations' nearest neighbours is inside it.
NEIGHBOURS = 10
CLEAR = 0.91
# The fewest features with which a group can stand clearly apart.
CLEAR_FEATURES = 5
# The principal components the clusters and their purity are read on.
DIRECTIONS = 30
KINDS = ("main", "group")
_COLUMNS = [
    "population",
    "kind",
    "observations",
    "share",
    "fields",
    "repeats",
    "largest_field",
    "largest_repeat",
    "technical_repeats",
    "defined_by",
    "defining",
    "purity",
    "clear",
    "rule",
    "rule_code",
    "rule_terms",
    "rule_recall",
    "rule_precision",
    "rule_held_out",
]


@owned("labels", "table", "settings")
@dataclass(frozen=True)
class Populations:
    """``labels``: each observation's population or group (``P1`` the main one; ``G1``,
    ``G2``, ...; ``None`` unassigned or incomplete), indexed like the observation table;
    ``table``: one row per population and group, with its ``kind``; ``settings``;
    ``members``: each one's observations and the observations its feature space could
    assess (``membership``); groups found in several spaces may overlap. When row
    labels (the index) of the table repeat, the observations are labelled by position."""

    labels: pd.Series
    table: pd.DataFrame
    settings: dict[str, Any]
    members: dict[str, tuple[pd.Index, pd.Index]] | None = None

    def membership(self, name: str) -> pd.Series:
        """1 for the observations in ``name``, 0 for the others assessed, missing for those
        its space could not assess (a missing value), indexed like ``labels``."""
        if self.members is None:
            assessed = self.labels.index
            inside = self.labels.index[self.labels.eq(name).to_numpy()]
        else:
            inside, assessed = self.members[name]
        values = pd.Series(np.nan, index=self.labels.index)
        values[values.index.isin(assessed)] = 0.0
        values[values.index.isin(inside)] = 1.0
        return values

    @property
    def names(self) -> list[str]:
        """The main population, then the groups, the largest first."""
        return list(self.table["population"])

    def of_kind(self, *kinds: str) -> list[str]:
        """The names of the populations of these ``kinds`` (``KINDS``)."""
        return list(self.table.loc[self.table["kind"].isin(kinds), "population"])


def _components(z: np.ndarray) -> tuple[np.ndarray, int]:
    """The principal components holding ``VARIANCE`` of the variance (at most
    ``MAX_COMPONENTS``), and how many."""
    centred = z - z.mean(axis=0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    variance = singular**2
    if variance.sum() == 0:
        return centred[:, :1], 1
    share = np.cumsum(variance) / variance.sum()
    k = int(min(MAX_COMPONENTS, np.searchsorted(share, VARIANCE) + 1, len(vt)))
    return centred @ vt[:k].T, k


def _directions(z: np.ndarray) -> np.ndarray:
    """``z`` on its first ``DIRECTIONS`` principal components; as it is with no more columns."""
    if not len(z) or z.shape[1] <= DIRECTIONS:
        return z
    centred = z - z.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:DIRECTIONS].T


def _cluster(points: np.ndarray, min_cells: int, one_allowed: bool = False) -> np.ndarray:
    """HDBSCAN labels (-1 unassigned); imported here, as umap-learn brings scikit-learn.
    ``one_allowed``: it may answer that the points are one cluster."""
    from sklearn.cluster import HDBSCAN

    clusterer = HDBSCAN(min_cluster_size=min_cells, copy=True, allow_single_cluster=one_allowed)
    return clusterer.fit_predict(points)


def _embedding(z: np.ndarray, random_state: int) -> np.ndarray:
    """The UMAP clustered: 15 neighbours, points packed tight (``min_dist`` 0), up to
    ``MAP_COMPONENTS`` dimensions."""
    return _umap(z, 15, 0.0, random_state, min(MAP_COMPONENTS, max(2, z.shape[1])))


def _purity(z: np.ndarray, member: np.ndarray) -> float:
    """The share of the ``NEIGHBOURS`` nearest neighbours of ``member``'s observations, on
    all the standardised features, that are in ``member`` too; the observations tied at the
    last distance share the places left, so duplicated values are read alike in any row order
    (``separation.tied_count``)."""
    from scipy.spatial import cKDTree

    k = min(NEIGHBOURS, len(z) - 1)
    if k < 1 or not member.any():
        return 0.0
    rows = np.flatnonzero(member)
    tree = cKDTree(z)
    # Each observation is its own nearest, at distance 0: its k-th neighbour is at column k.
    distance, nearest = tree.query(z[rows], k=min(k + 2, len(z)))
    last = distance[:, k]
    tied = (distance[:, k + 1 :] <= last[:, None] * (1 + TIE)).any(axis=1)
    inside = float((member[nearest[~tied, : k + 1]].sum(axis=1) - 1).sum())
    if tied.any():
        points, first, copies = np.unique(
            z[rows[tied]], axis=0, return_index=True, return_counts=True
        )
        radii = last[tied][first]
        found = [_tied(tree, member, p, r, k) for p, r in zip(points, radii, strict=True)]
        inside += float(copies @ np.array(found))
    return inside / (len(rows) * k)


def _tied(tree: Any, member: np.ndarray, point: np.ndarray, radius: float, k: int) -> float:
    """How many of the ``k`` nearest neighbours of ``member``'s observation at ``point`` are in
    ``member``, those tied at ``radius``, the ``k``-th distance, sharing the places left."""
    near = np.asarray(tree.query_ball_point(point, radius * (1 + TIE)), dtype=int)
    closer = np.linalg.norm(tree.data[near] - point, axis=1) < radius * (1 - TIE)
    counts = np.array([[(member[near] & s).sum(), s.sum()] for s in (closer, ~closer)], float)
    counts[0 if radius > 0 else 1] -= 1  # the observation itself
    (nearer, all_nearer), (level, all_level) = counts
    return float(tied_count(nearer, level, k - all_nearer, all_level))


def _defining(
    z: np.ndarray, member: np.ndarray, features: Sequence[str]
) -> list[tuple[str, float]]:
    """The features that set ``member`` apart, by Cohen's d against the other observations."""
    inside, outside = z[member], z[~member]
    if len(inside) < 2 or len(outside) < 2:
        return []
    d = np.array([cohen_d(inside[:, j], outside[:, j]) for j in range(z.shape[1])])
    order = np.argsort(-np.abs(np.nan_to_num(d)))
    return [(features[i], float(d[i])) for i in order[:DEFINING] if np.isfinite(d[i])]


def defined_by(pairs: Sequence[tuple[str, float]]) -> str:
    """``high dna_intensity (d +4.1), low area (d -2.3)``."""
    return ", ".join(f"{traits([(f, d)])} (d {d:+.1f})" for f, d in pairs)


def traits(pairs: Sequence[tuple[str, float]]) -> str:
    """``high dna_intensity, low area``: the defining features without their d."""
    return ", ".join(f"{'high' if d > 0 else 'low'} {f}" for f, d in pairs)


def _kinds(raw: np.ndarray, z: np.ndarray) -> dict[int, tuple[str, float]]:
    """Each cluster's kind (``KINDS``) and purity (see the module)."""
    sizes = pd.Series(raw[raw >= 0]).value_counts()
    judged: dict[int, tuple[str, float]] = {}
    for cluster, size in sizes.items():
        member = raw == cluster
        if size / len(raw) > MAIN_SHARE:
            judged[int(cluster)] = ("main", np.nan)
            continue
        purity = _purity(z, member)
        judged[int(cluster)] = ("group", purity)
    return judged


def _clear(purity: float, features: int) -> bool:
    """Whether a group of this ``purity`` stands clearly apart, on this many features."""
    return bool(purity >= CLEAR and features >= CLEAR_FEATURES)


def _one_cloud(clusters: _Clusters, judged: dict[int, tuple[str, float]]) -> bool:
    """Whether the observations may be one cloud (see the module): no group reaches ``CLEAR``,
    and HDBSCAN allowed to answer one cluster finds no group."""
    if clusters.embedded is None or any(purity >= CLEAR for _, purity in judged.values()):
        return False
    if not any(kind == "group" for kind, _ in judged.values()):
        return True
    raw = _cluster(clusters.embedded, clusters.size, one_allowed=True)
    sizes = pd.Series(raw[raw >= 0]).value_counts()
    return bool((sizes / len(raw) > MAIN_SHARE).all())


def _names(raw: np.ndarray, judged: dict) -> dict[int, str]:
    """``P1`` for the main population, ``G1``, ``G2``, ... for the groups, the largest first;
    none when nothing but a main population is found."""
    found = list(judged)
    if not any(judged[c][0] == "group" for c in found):
        return {}
    found.sort(key=lambda c: (judged[c][0] != "main", -int((raw == c).sum())))
    names, groups = {}, 0
    for cluster in found:
        if judged[cluster][0] == "main":
            names[cluster] = "P1"
        else:
            groups += 1
            names[cluster] = f"G{groups}"
    return names


def _support(member: np.ndarray, field_keys: pd.Series, meta: pd.DataFrame) -> dict[str, Any]:
    """The shares of ``member``'s observations in its largest field and in its largest
    biological repeat, and the technical repeats holding it (``None`` without the column)."""

    def largest(keys: pd.Series) -> float:
        return float(keys[member].value_counts().iloc[0] / member.sum())

    repeat = largest(meta[REPEAT_COLUMN]) if REPEAT_COLUMN in meta else None
    held = {"largest_field": largest(field_keys), "largest_repeat": repeat}
    if TECHNICAL_REPEAT_COLUMN not in meta:
        return {**held, "technical_repeats": None}
    columns = [c for c in (CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN) if c in meta]
    wells = set(row_keys(meta.loc[member], columns))
    return {**held, "technical_repeats": len(wells)}


def find_populations(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    min_cells: int | None = None,
    max_points: int = MAX_POINTS,
    random_state: int = 0,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    weights: Mapping[str, float] | None = None,
    named_by: Sequence[str] | None = None,
    blocks: Mapping[str, Sequence[str]] | None = None,
) -> Populations:
    """The main population and the groups of ``features`` over every observation (see the
    module). ``weights`` and ``blocks`` weigh the standardised features, as ``embed`` takes
    them (``blocks``: the combined space of several feature tables); ``named_by`` are the
    features a group's description and rule may name (default all; none, an empty
    sequence, leaves every group undescribed)."""
    features = list(dict.fromkeys(column_names(features, "features")))
    objects = one_label_each(objects)  # a member is found again by its label (#480)
    max_points = as_count(max_points, "max_points", 100)
    random_state = check_seed(random_state)
    data = validate_input_tables(
        objects,
        fovs=fovs,
        feature_cols=features,
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
    )
    space = _space(data, features, weights, named_by, blocks)
    main = space._replace(z=_directions(space.z))
    clusters = _clusters(data, main, min_cells, max_points, random_state)
    raw = clusters.raw
    judged = _kinds(raw, main.z)
    names = _names(raw, judged)
    labels = pd.Series([None] * len(data.objects), index=data.objects.index, dtype=object)
    labels.iloc[np.flatnonzero(space.complete)] = [names.get(c) for c in raw]
    # One key per field: the FOV identity (its groups and its identifier).
    keys = canonical_row_codes(clusters.meta, list(data.fov_key))
    rows = [
        _population_row(
            space, clusters.meta, keys, raw == cluster, name, judged[cluster], random_state
        )
        for cluster, name in names.items()
    ]
    table = pd.DataFrame(rows, columns=_COLUMNS)
    settings = _settings(data, space, clusters, names, random_state, weights, blocks)
    settings["one_cloud"] = _one_cloud(clusters, judged)
    assessed = data.objects.index[space.complete]
    members = {
        name: (labels.index[labels.eq(name).to_numpy()], assessed) for name in names.values()
    }
    return Populations(labels, table, settings, members)


class _Space(NamedTuple):
    """The feature space clustered: which observations hold every value (``complete``),
    those standardised and weighted (``z``), the features that vary (``kept``) and their
    values in their own units, and the positions in ``kept`` a group may be named by."""

    complete: np.ndarray
    z: np.ndarray
    kept: list[str]
    values: np.ndarray
    named: list[int]


def _space(
    data: ValidatedInput,
    features: list[str],
    weights: Mapping[str, float] | None,
    named_by: Sequence[str] | None,
    blocks: Mapping[str, Sequence[str]] | None,
) -> _Space:
    """The observations with every value, standardised, the features that vary weighed as
    ``embed`` weighs them, and the features a group may be named by."""
    matrix = data.feature_matrix()
    complete = ~np.isnan(matrix).any(axis=1)
    if complete.any():
        z, varies = _standardised(matrix[complete])
    else:  # no observation with every value: nothing to cluster, said as not assessed
        z, varies = np.zeros((0, 0)), np.zeros(len(features), dtype=bool)
    kept = [f for f, v in zip(features, varies, strict=True) if v]
    z = combined(z, kept, weights, blocks)
    values = matrix[complete][:, np.flatnonzero(varies)]
    named = [i for i, f in enumerate(kept) if named_by is None or f in set(named_by)]
    named = named if named or named_by is not None else list(range(len(kept)))
    return _Space(complete, z, kept, values, named)


class _Clusters(NamedTuple):
    """Each complete observation's cluster (``raw``, -1 unassigned), its field's row of the
    FOV table (``meta``), the observations clustered, the smallest group and the principal
    components the rest were assigned on; the map clustered (``embedded``, ``None`` when not
    clustered)."""

    raw: np.ndarray
    meta: pd.DataFrame
    sample: np.ndarray
    size: int
    components: int
    embedded: np.ndarray | None

    @property
    def clustered(self) -> bool:
        """Whether there were enough observations to cluster."""
        return self.embedded is not None


def _clusters(
    data: ValidatedInput,
    space: _Space,
    min_cells: int | None,
    max_points: int,
    random_state: int,
) -> _Clusters:
    """HDBSCAN on the UMAP of at most ``max_points`` observations, balanced over the
    conditions; the others take the cluster of their nearest clustered neighbour on the
    principal components."""
    n = int(space.complete.sum())
    size = as_count(min_cells, "min_cells", 2) if min_cells is not None else None
    points, k = _components(space.z) if len(space.kept) else (np.zeros((n, 1)), 0)
    meta = data.fovs.iloc[fov_positions(data, data.fovs)[space.complete]].reset_index(drop=True)
    conditions = meta[CONDITION_COLUMN].to_numpy() if CONDITION_COLUMN in meta else np.zeros(n)
    sample = _sample(conditions, max_points, np.random.default_rng(random_state))
    # A share of the observations clustered, not of all of them: above ``max_points`` a
    # share of the whole table would grow past what the sample can hold.
    size = size or max(MIN_CELLS, round(MIN_SHARE * len(sample)))
    raw, embedded = np.full(n, -1), None
    # Too few observations (or no feature that varies) for two clusters of ``size``: not
    # clustered, which is not a continuum.
    clustered = bool(len(space.kept)) and n > 0 and len(sample) >= 2 * size + 2
    if clustered:
        embedded = _embedding(space.z[sample], random_state)
        raw[sample] = _cluster(embedded, size)
    if clustered and len(sample) < n:
        from scipy.spatial import cKDTree

        rest = np.setdiff1d(np.arange(n), sample)
        _, nearest = cKDTree(points[sample]).query(points[rest])
        raw[rest] = raw[sample][nearest]
    return _Clusters(raw, meta, sample, size, k, embedded)


def _population_row(
    space: _Space,
    meta: pd.DataFrame,
    keys: Any,
    member: np.ndarray,
    name: str,
    judged: tuple[str, float],
    random_state: int,
) -> dict[str, Any]:
    """One population's row: its size, fields and repeats, the features that set it apart
    and, for a group, the simplest rule that picks it out."""
    kind, purity = judged
    named = space.named
    field_keys = pd.Series(keys)
    pairs = _defining(space.z[:, named], member, [space.kept[i] for i in named]) if named else []
    # The rule on the features in their own units, for a group (the main one is the rest).
    rule = (
        population_rule(
            space.values[:, named],
            member,
            [space.kept[i] for i in named],
            random_state,
            groups=keys,
        )
        if kind == "group" and named
        else Rule((), np.nan, np.nan)
    )
    return {
        "population": name,
        "kind": kind,
        "observations": int(member.sum()),
        "share": float(member.mean()),
        "fields": int(field_keys[member].nunique()),
        "repeats": int(meta.loc[member, REPEAT_COLUMN].nunique()) if REPEAT_COLUMN in meta else 1,
        **_support(member, field_keys, meta),
        "defined_by": defined_by(pairs),
        "defining": pairs,
        "purity": purity,
        "clear": kind == "group" and _clear(purity, len(space.kept)),
        "rule": rule.words(),
        "rule_code": rule.code(),
        "rule_terms": rule.terms,
        "rule_recall": rule.recall,
        "rule_precision": rule.precision,
        "rule_held_out": rule.held_out,
    }


def _settings(
    data: ValidatedInput,
    space: _Space,
    clusters: _Clusters,
    names: dict[int, str],
    random_state: int,
    weights: Mapping[str, float] | None,
    blocks: Mapping[str, Sequence[str]] | None,
) -> dict[str, Any]:
    """The settings of ``find_populations``: what was clustered and how."""
    n, kept = int(space.complete.sum()), space.kept
    return {
        "features": kept,
        "components": clusters.components,
        "variance": VARIANCE,
        "map_components": min(MAP_COMPONENTS, max(2, len(kept))),
        "compatibility_layout": COMPATIBILITY_LAYOUT,
        "min_cells": int(clusters.size),
        "purity": CLEAR,
        "clear_features": CLEAR_FEATURES,
        "directions": DIRECTIONS,
        "neighbours": NEIGHBOURS,
        "observations": n,
        "incomplete_observations": int((~space.complete).sum()),
        "assigned": float(np.isin(clusters.raw, list(names)).mean()) if n else 0.0,
        "sampled": len(clusters.sample),
        "clustered": clusters.clustered,
        "random_state": random_state,
        "observation_unit": data.observation_unit,
        "observation_unit_declared": data.observation_unit_declared,
        "weights": dict(weights) if weights else None,
        "blocks": {name: list(columns) for name, columns in blocks.items()} if blocks else None,
        "named_by": [kept[i] for i in space.named],
    }


__all__ = [
    "CLEAR",
    "CLEAR_FEATURES",
    "KINDS",
    "MIN_CELLS",
    "MIN_SHARE",
    "Populations",
    "defined_by",
    "find_populations",
]
