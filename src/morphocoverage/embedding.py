"""PCA and UMAP of the declared features: how the conditions sit in the space of all of them.

With many features, a plot per feature cannot show whether the conditions separate on a
combination of them. ``embed`` places every observation in two dimensions, two ways:

- **PCA** of the robustly standardised features (each centred on its median and divided
  by its MAD as an SD, or by its SD where the MAD is under a quarter of the SD; a feature
  constant up to rounding is left out), with the share of the variance each axis
  holds and the ``loadings``: how much each feature weighs on each axis, the ``top`` features (the
  discovery's best-ranked ones) marked, so the axes can be read in features;
- **UMAP** of the same standardised features (``umap-learn``: ``n_neighbors``,
  ``min_dist``, seeded by ``random_state``), which keeps neighbourhoods rather than
  variance and so can show groups PCA mixes.

With ``blocks`` (each feature table's columns; a ``_table_weights.Tables`` also says which are
of named features), the standardised tables are weighted before both: the weighted combined
space of several feature tables (``feature_tables.mfa_weights``), and the settings give each
table's share of each axis (``table_shares``). ``weights`` (a fixed weight per feature, the
others 1) multiply the standardised features as given.

The floor on the MAD (owner, 2026-10-06): a column with just under half its values at one
value, as an embedding's ReLU outputs, has a MAD far below its spread, and divided by it
alone would carry thousands of times the variance of the others. Below a quarter of the SD
(``statistics.robust_sd``'s geometry rule), the SD scales it, so no column carries more than
16 times the variance of another's middle; a column whose MAD is at least a quarter of its
SD, as in normal, skewed or moderately heavy-tailed data, is scaled by its MAD as before. A
column constant up to rounding (single-precision noise around one value) is left out, as
the novelty transform refuses it (audit 12).

Both are descriptions, not tests: a separation in either is a pattern to read with the
discovery's tests, and its absence does not show the conditions alike. Observations with a
missing value in any feature are left out (counted). Above ``max_points`` observations, UMAP
runs on a seeded sample (PCA uses every observation): the same share of every condition, but
at least ``LEAST_OF_EACH`` of each, or all it has (``least_of_each``); the settings say how
many. Values are used as given: pass the normalised table (``Setup.prepared``) to embed values
relative to each repeat's control.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ._checks import as_count, check_seed
from ._frozen import owned
from ._repeat_statistics import rank_correlations
from .feature_tables import mfa_weights, table_shares
from .metadata import CONDITION_COLUMN, REPEAT_COLUMN, column_names
from .schema import ValidatedInput, fov_positions, validate_input_tables
from .statistics import MAD_TO_SD_ROUNDED, robust_sd

MIN_FEATURES = 3
# Of a map: every observation up to here (owner, 31 December 2026 and 1 January 2027); above, a
# sample, which holds at least ``LEAST_OF_EACH`` of each condition, or all it has (fewer with more
# than 100 conditions: ``least_of_each``).
MAX_POINTS = 200_000
LEAST_OF_EACH = 1000
N_NEIGHBORS = 15
MIN_DIST = 0.1
# umap-learn 0.6's ``compatibility_layout`` (owner, 2026-11-26, #644; 2027-01-01): True is the 0.5
# layout and today's default; it is passed explicitly so no installed version decides it. ``False``,
# the layout umap-learn plans as its default, is several times faster, but draws islands that are
# not there (``data/simulations/false_islands.py``).
COMPATIBILITY_LAYOUT = True
# The principal components that a map of a wider table reads: the noise of hundreds of columns
# hides small groups.
DIRECTIONS = 30
# The MorphoBricks column naming an object within its image (CellPatcher's patches).
LABEL_COLUMN = "label_id"


class TooFewFeatures(ValueError):
    """Fewer than ``MIN_FEATURES`` features vary, so there is no embedding to compute."""


@owned("points", "loadings", "settings")
@dataclass(frozen=True)
class Embedding:
    """``points``: one row per observation kept (its condition and biological repeat when
    the tables have them, its ``field`` and the other columns that name a field, such as its
    technical repeat (``settings["fov_key"]``), its ``observation``, which is its index in the
    observation table, its ``label_id`` when the table has one, ``pc1``, ``pc2``, ``umap1``
    and ``umap2``; UMAP NaN for observations outside its sample); ``loadings``: one row per
    feature (``pc1``, ``pc2``, ``top``); ``explained``: the share of the variance on each PCA
    axis; ``settings``."""

    points: pd.DataFrame
    loadings: pd.DataFrame
    explained: tuple[float, float]
    settings: dict[str, Any]


def robust_scale(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each column's median and robust scale, ``statistics.robust_sd``'s geometry rule: its
    MAD as an SD, or its SD where the MAD is under a quarter of it (see the module); 0 for a
    column constant up to rounding. The one robust standardisation of the maps, the
    fingerprint of a wide table and the whole-table test (owner, 2026-10-06)."""
    scale = robust_sd(matrix, "geometry", MAD_TO_SD_ROUNDED)
    return np.median(matrix, axis=0), scale


def robust_z(matrix: np.ndarray) -> np.ndarray:
    """``matrix`` robustly standardised (``robust_scale``); a constant column is 0."""
    centre, scale = robust_scale(matrix)
    return (matrix - centre) / np.where(scale > 0, scale, 1.0)


def robust_components(matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre, scale and the first ``k`` loadings of the robustly standardised ``matrix``
    (complete rows), the centre folding in the standardised columns' means; a column with
    one value gets scale 1 and no weight. The fit of a wide table's fingerprint
    (``multivariate_outcomes.ComponentsError``); ``ValueError`` when ``matrix`` cannot give
    ``k`` components."""
    centre, scale = robust_scale(matrix)
    varies = scale > 0
    scale = np.where(varies, scale, 1.0)
    z = (matrix - centre) / scale
    means = z.mean(axis=0)
    _, _, vt = np.linalg.svd((z - means)[:, varies], full_matrices=False)
    if len(vt) < k:
        raise ValueError(f"{len(matrix)} rows and {int(varies.sum())} varying columns")
    loadings = np.zeros((k, matrix.shape[1]))
    loadings[:, varies] = vt[:k]
    # One sign for one data set: the largest loading of each component is positive.
    for row in loadings:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    return centre + means * scale, scale, loadings


def _standardised(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and MAD-scaled columns (``robust_scale``), and which columns vary."""
    centre, scale = robust_scale(matrix)
    varies = scale > 0
    return (matrix[:, varies] - centre[varies]) / scale[varies], varies


def _in_sd(
    z: np.ndarray, features: Sequence[str], carried: Sequence[str] | None
) -> dict[str, np.ndarray]:
    """What rides on the points (``z:<feature>``): the standardised values, in SD, of the
    features in ``carried`` (all without it)."""
    held = set(features if carried is None else carried)
    return {f"z:{f}": z[:, i].copy() for i, f in enumerate(features) if f in held}


def combined(
    z: np.ndarray,
    features: Sequence[str],
    weights: Mapping[str, float] | None = None,
    blocks: Mapping[str, Sequence[str]] | None = None,
) -> np.ndarray:
    """``z`` with each table weighted as the combined space weighs it (``blocks``,
    ``feature_tables.mfa_weights``), then each column times its fixed weight (``weights``);
    ``z`` itself without either."""
    if blocks:
        z = z * mfa_weights(z, features, blocks)
    return weighted(z, features, weights)


def weighted(
    z: np.ndarray, features: Sequence[str], weights: Mapping[str, float] | None
) -> np.ndarray:
    """``z`` with each column times its feature's weight (1 when not given); ``z`` itself
    without ``weights``."""
    if not weights:
        return z
    return z * np.array([float(weights.get(f, 1.0)) for f in features])


def _pca(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """The first two principal components, the loadings and the shares of variance."""
    centred = z - z.mean(axis=0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    variance = singular**2
    share = variance / variance.sum() if variance.sum() > 0 else np.zeros_like(variance)
    # A sign convention, so the same data always gives the same picture: the largest
    # loading of each axis is positive.
    for axis in range(min(2, len(vt))):
        if vt[axis, np.argmax(np.abs(vt[axis]))] < 0:
            vt[axis] = -vt[axis]
    scores = centred @ vt[:2].T
    if scores.shape[1] < 2:
        scores = np.column_stack([scores, np.zeros(len(scores))])
    loadings = vt[:2].T if len(vt) >= 2 else np.column_stack([vt[:1].T, np.zeros(len(vt[0]))])
    shares = (float(share[0]), float(share[1]) if len(share) > 1 else 0.0)
    return scores, loadings, shares


def axis_correlations(points: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """How each of ``features`` (its ``z:`` column of ``points``) goes with PC1 and PC2:
    Spearman's correlation within each biological repeat, then the mean of the repeats, so a
    difference between repeats gives none. It describes the map: no test."""
    held = (
        [points] if REPEAT_COLUMN not in points else [g for _, g in points.groupby(REPEAT_COLUMN)]
    )
    read = ["pc1", "pc2", *(f"z:{f}" for f in features)]
    each = [rank_correlations(g[read].to_numpy(float))[2:, :2] for g in held if len(g) > 2]
    mean = np.mean(each, axis=0) if each else np.full((len(features), 2), np.nan)
    return pd.DataFrame(mean, index=list(features), columns=["pc1", "pc2"])


def _sample(
    conditions: np.ndarray, max_points: int, rng: np.random.Generator, least: int = 1
) -> np.ndarray:
    """Indices of a sample of the same share of every condition, at least one observation of
    each, ``max_points`` in all but for the rounding (half an observation per condition).

    When keeping one of each of many small conditions would take it further, the largest
    conditions give way (#173); more conditions than ``max_points`` cannot be sampled
    (``ValueError``). With ``least`` above 1, a condition whose share is smaller gives that many, or
    all it has (``least_of_each``: fewer when the conditions are too many for it), and the others
    the same share of what is left."""
    if len(conditions) <= max_points:
        return np.arange(len(conditions))
    share = max_points / len(conditions)
    members = [np.flatnonzero(conditions == value) for value in pd.unique(conditions)]
    if len(members) > max_points:
        raise ValueError(
            f"max_points={max_points} is fewer than the {len(members)} conditions to sample: "
            "raise it to at least one point per condition"
        )
    sizes = [len(rows) for rows in members]
    if least > 1:
        takes = _shares(np.array(sizes), max_points, least_of_each(len(members), max_points, least))
    else:
        takes = [max(1, round(share * n)) for n in sizes]
    if sum(takes) > max_points + len(members) / 2:
        while sum(takes) > max_points:
            takes[int(np.argmax(takes))] -= 1
    chosen = [rng.choice(rows, take, replace=False) for rows, take in zip(members, takes)]
    return np.sort(np.concatenate(chosen))


def least_of_each(conditions: int, max_points: int, least: int = LEAST_OF_EACH) -> int:
    """The fewest observations of each of ``conditions`` that a map of ``max_points`` shows (all of
    a smaller one): ``least``, or fewer so that these take half of the places at most. The others
    are shared, or a large control among hundreds of conditions would nearly vanish (#978)."""
    return max(1, min(least, max_points // (2 * max(conditions, 1))))


def _shares(sizes: np.ndarray, total: int, least: int) -> list[int]:
    """How many of each of ``sizes`` to take for ``total`` in all: one share for every size, but
    ``least`` (or all) of each whose share is smaller."""
    floors = np.minimum(sizes, least)
    held = np.zeros(len(sizes), dtype=bool)
    while True:
        share = (total - floors[held].sum()) / sizes[~held].sum()
        under = ~held & (share * sizes < floors)
        if not under.any():
            break
        held |= under
        if held.all():
            return floors.tolist()
    each = zip(sizes.tolist(), floors.tolist(), held, strict=True)
    return [floor if alone else round(share * n) for n, floor, alone in each]


class UmapPoints(NamedTuple):
    """The points a UMAP places: their rows of ``Embedding.points`` (``index``), their
    standardised features and the UMAP's settings."""

    index: np.ndarray
    z: np.ndarray
    n_neighbors: int
    min_dist: float
    random_state: int

    def coordinates(self) -> np.ndarray:
        """The UMAP: the long step of an embedding."""
        return _umap(self.z, self.n_neighbors, self.min_dist, self.random_state)


def embed(
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    *,
    features: Sequence[str],
    top: Sequence[str] = (),
    carry: Sequence[str] = (),
    umap: bool | Callable[[UmapPoints], np.ndarray] = True,
    max_points: int = MAX_POINTS,
    n_neighbors: int = N_NEIGHBORS,
    min_dist: float = MIN_DIST,
    random_state: int = 0,
    fov_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    observation_unit: str | None = None,
    weights: Mapping[str, float] | None = None,
    standardised: Sequence[str] | None = None,
    blocks: Mapping[str, Sequence[str]] | None = None,
) -> Embedding:
    """PCA (and, with ``umap``, UMAP) of ``features`` (see the module); needs at least
    ``MIN_FEATURES`` features that vary (else ``TooFewFeatures``). ``carry`` are observation
    columns copied onto the points (a population, a label); the points also hold each
    feature's standardised value (``z:<feature>``), for colouring the maps and describing a
    selection (of the features in ``standardised`` only, when given); ``weights`` and
    ``blocks`` weigh the standardised features (see the module). ``umap`` may be a function
    that gives the coordinates of the ``UmapPoints``: NaN to place them later (``with_umap``)."""
    features = list(dict.fromkeys(column_names(features, "features")))
    max_points = as_count(max_points, "max_points", 10)
    n_neighbors = as_count(n_neighbors, "n_neighbors", 2)
    random_state = check_seed(random_state)
    data = validate_input_tables(
        objects,
        fovs=fovs,
        feature_cols=features,
        fov_col=fov_col,
        group_cols=group_cols,
        observation_unit=observation_unit,
    )
    matrix = data.feature_matrix()
    positions = fov_positions(data, data.fovs)
    complete = ~np.isnan(matrix).any(axis=1)
    z, varies = _standardised(matrix[complete])
    kept_features = [f for f, v in zip(features, varies, strict=True) if v]
    if len(kept_features) < MIN_FEATURES:
        raise TooFewFeatures(
            f"an embedding needs at least {MIN_FEATURES} features that vary; "
            f"{len(kept_features)} of {len(features)} do"
        )
    own, z = _in_sd(z, kept_features, standardised), combined(z, kept_features, weights, blocks)
    scores, loadings, explained = _pca(z)
    points = _points(data, positions, complete, own, scores, carry)
    sampled = 0
    if umap:
        sampled = _add_umap(points, z, max_points, (n_neighbors, min_dist, random_state), umap)
    table = pd.DataFrame(
        {
            "feature": kept_features,
            "pc1": loadings[:, 0],
            "pc2": loadings[:, 1],
            "top": [f in set(top) for f in kept_features],
        }
    )
    settings = {
        "features": kept_features,
        "constant_features": [f for f, v in zip(features, varies, strict=True) if not v],
        "observations": int(complete.sum()),
        "incomplete_observations": int((~complete).sum()),
        **_umap_settings(points, z, sampled, max_points),
        "n_neighbors": _neighbours(n_neighbors, sampled) if sampled else n_neighbors,
        "min_dist": float(min_dist),
        "compatibility_layout": COMPATIBILITY_LAYOUT,
        "random_state": random_state,
        "fov_col": data.fov_col,
        "fov_key": list(data.fov_key),
        "observation_unit": data.observation_unit,
        "observation_unit_declared": data.observation_unit_declared,
        "weights": dict(weights) if weights else None,
        # The combined space: each table's share of PC1 and PC2 (owner, 2026-10-06).
        "table_shares": table_shares(loadings, kept_features, blocks) if blocks else None,
        "table_columns": (
            {n: sum(c in set(kept_features) for c in cols) for n, cols in blocks.items()}
            if blocks
            else None
        ),
    }
    return Embedding(points, table, explained, settings)


def _points(
    data: ValidatedInput,
    positions: np.ndarray,
    complete: np.ndarray,
    own: dict[str, np.ndarray],
    scores: np.ndarray,
    carry: Sequence[str],
) -> pd.DataFrame:
    """One row per complete observation: its condition, repeat, field and the other columns
    that name its field (``fov_key``: two wells may each have a field 1), where it came
    from, the ``carry`` columns, the standardised features (``own``), the PCA scores and UMAP
    columns still empty."""
    meta = data.fovs.iloc[positions[complete]].reset_index(drop=True)
    columns = [c for c in (CONDITION_COLUMN, REPEAT_COLUMN) if c in meta]
    # Every column at once: inserted one by one, hundreds of features fragment the frame.
    built: dict[str, Any] = {c: meta[c].to_numpy() for c in columns}
    if data.fov_col in meta and data.fov_col not in columns:
        built["field"] = meta[data.fov_col].to_numpy()
    for column in data.fov_key:
        if column not in columns and column != data.fov_col:
            built[column] = meta[column].to_numpy()
    kept_rows = data.objects.loc[complete]
    # Where each point came from, to find the observation again (#74).
    built["observation"] = kept_rows.index.to_numpy()
    if LABEL_COLUMN in kept_rows:
        built[LABEL_COLUMN] = kept_rows[LABEL_COLUMN].to_numpy()
    for column in carry:
        if column in kept_rows:
            built[column] = kept_rows[column].to_numpy()
    built |= own
    built["pc1"], built["pc2"] = scores[:, 0], scores[:, 1]
    built["umap1"], built["umap2"] = np.full(len(scores), np.nan), np.full(len(scores), np.nan)
    return pd.DataFrame(built, index=pd.RangeIndex(len(scores)))


def _umap_settings(
    points: pd.DataFrame, z: np.ndarray, sampled: int, max_points: int
) -> dict[str, int | None]:
    """The settings that say how many ``points`` a UMAP places, at least how many of each
    condition, and on how many principal components of ``z`` (``None``: on its columns)."""
    conditions = points[CONDITION_COLUMN].nunique() if CONDITION_COLUMN in points else 1
    return {
        "umap_points": sampled,
        "least_of_each": least_of_each(conditions, max_points),
        "directions": DIRECTIONS if z.shape[1] > DIRECTIONS else None,
    }


def with_umap(embedding: Embedding, index: np.ndarray, coordinates: np.ndarray) -> Embedding:
    """``embedding`` with the UMAP ``coordinates`` of the rows ``index`` of its points."""
    points = embedding.points.copy()
    points.loc[index, ["umap1", "umap2"]] = coordinates
    return replace(embedding, points=points)


def _add_umap(
    points: pd.DataFrame,
    z: np.ndarray,
    max_points: int,
    settings: tuple[int, float, int],
    umap: bool | Callable[[UmapPoints], np.ndarray],
) -> int:
    """Fill the UMAP columns of the ``points`` that the maps show (``_sample``) with their
    UMAP, or what ``umap`` gives for it, under ``settings`` (the neighbours, the least distance,
    the seed); the number of points shown."""
    place = umap if callable(umap) else UmapPoints.coordinates
    conditions = (
        points[CONDITION_COLUMN].to_numpy() if CONDITION_COLUMN in points else np.zeros(len(points))
    )
    rng = np.random.default_rng(settings[-1])
    index = _sample(conditions, max_points, rng, LEAST_OF_EACH)
    points.loc[index, ["umap1", "umap2"]] = place(
        UmapPoints(index, directions(z)[index], *settings)
    )
    return len(index)


def _neighbours(asked: int, points: int) -> int:
    """The neighbours the UMAP uses: those ``asked`` for, fewer with too few ``points``."""
    return min(asked, max(2, points - 1))


def directions(z: np.ndarray) -> np.ndarray:
    """``z`` on its first ``DIRECTIONS`` principal components; as it is with no more columns."""
    if not len(z) or z.shape[1] <= DIRECTIONS:
        return z
    centred = z - z.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:DIRECTIONS].T


def map_sample(conditions: np.ndarray, random_state: int) -> np.ndarray:
    """The observations that the maps show: every one up to ``MAX_POINTS``."""
    return _sample(conditions, MAX_POINTS, np.random.default_rng(random_state), LEAST_OF_EACH)


def map_of(z: np.ndarray, random_state: int) -> tuple[np.ndarray, str]:
    """The UMAP that the report's map shows of the observations of ``map_sample``, whose
    standardised features are ``z``, on their ``directions``, and its ``map_key``; kept for the map
    (``map_made``)."""
    made = UmapPoints(np.arange(len(z)), z, N_NEIGHBORS, MIN_DIST, random_state)
    key = map_key(made)
    if key not in _MADE:
        _keep({key: made.coordinates()})
    return _MADE[key].copy(), key


def _keep(made: dict[str, np.ndarray]) -> None:
    """Keep the maps ``made``, and ``MAPS_KEPT`` in all: the latest."""
    _MADE.update(made)
    while len(_MADE) > MAPS_KEPT:
        _MADE.pop(next(iter(_MADE)))


def with_maps(function: Callable[..., Any], *args: Any) -> tuple[Any, dict[str, np.ndarray]]:
    """``function(*args)`` and the maps kept, for a worker process, whose own are lost with it:
    ``kept_from`` keeps them in the process that reads the result."""
    return function(*args), dict(_MADE)


def kept_from(done: tuple[Any, dict[str, np.ndarray]]) -> Any:
    """The result of ``with_maps``, its maps kept in this process."""
    result, made = done
    _keep(made)
    return result


# The maps the groups were searched on, by what each was made of: a report shows them again.
_MADE: dict[str, np.ndarray] = {}
MAPS_KEPT = 16


def map_key(points: UmapPoints) -> str:
    """What a map is made of, so that only the same one is shown again."""
    z = np.ascontiguousarray(points.z)
    said = (z.shape, z.dtype.str, points.n_neighbors, points.min_dist, points.random_state)
    return hashlib.sha256(repr(said).encode() + z.tobytes()).hexdigest()


def map_made(points: UmapPoints) -> np.ndarray | None:
    """The map of ``points`` when the groups were searched on it (``map_of``) and it is kept here,
    else None."""
    return _MADE.get(map_key(points))


def _umap(z: np.ndarray, n_neighbors: int, min_dist: float, random_state: int) -> np.ndarray:
    """The UMAP coordinates of ``z``, on one thread, for the seed to hold on every computer
    (imported here: loading umap-learn takes seconds)."""
    import umap

    neighbours = _neighbours(n_neighbors, len(z))
    reducer = umap.UMAP(
        n_neighbors=neighbours,
        min_dist=min_dist,
        random_state=random_state,
        n_jobs=1,
        compatibility_layout=COMPATIBILITY_LAYOUT,
    )
    return reducer.fit_transform(z)


__all__ = [
    "MIN_FEATURES",
    "Embedding",
    "TooFewFeatures",
    "embed",
    "robust_components",
    "robust_scale",
    "robust_z",
]
