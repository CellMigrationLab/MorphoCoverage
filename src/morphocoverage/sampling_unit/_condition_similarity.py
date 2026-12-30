"""How far apart the conditions are over all the features at once (private; the page's "Which
conditions are more similar to each other?"; owner, 28 December 2026).

- **Scale** (``scaled``): in each repeat, every feature minus the control's mean, divided by the
  control's SD; without the control there, by the SD within that repeat's conditions. A feature
  without a spread in one of the repeats is left out.
- **Weights** (``feature_weights``): the features of a table whose rank correlation is about
  ``ALIKE`` or more (average linkage) form a group; each group counts once, and each table as in
  the combined space (``_table_weights.Tables.sharing``).
- **Distance**: in each repeat holding both conditions with ``MIN_FIELDS`` fields or more, the
  distance between their mean observations, minus its mean when their fields are mixed (what
  chance gives), never below 0; then the mean over the repeats.
- **Exploratory p**: the fields of both are mixed within each repeat (``_label_shuffles``).
- **Reproducible p**: a one-sided t-test over the repeats that log(distance / chance) is above 0,
  from ``MIN_REPEATS`` repeats.
- Two conditions never in one repeat are compared through the control each shares repeats with:
  a distance, without a p, as it can hold a difference between the repeats. A condition with no
  link to another is left out (``apart``).
- **Tables** (``table_tree``): two sets of columns are alike when they place the same observations
  close together and the same far apart: the rank correlation of the distances between them.
- **Tree**: average linkage; ``support`` is how often each branch comes back when the fields are
  drawn again within each condition and repeat.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform

from .._repeat_statistics import column_spreads, paired_t, rank_correlations
from .._seeds import group_rng
from .._table_weights import Tables
from ..statistics import ALPHA, monte_carlo_p, resample_indices, spread_is_zero_at
from ._label_shuffles import MIN_ASSIGNMENTS, assignments, count_at_least, permuted_within
from .contrast_repeats import MIN_REPEATS

ALIKE = 0.7
MIN_FIELDS = 2
MIN_CONDITIONS = 3
PERMUTATIONS = 1999
REDRAWS = 1000
# A branch that comes back this often is drawn as one to trust.
TRUSTED = 0.8
# The observations the rank correlations read, at most (a seeded sample).
_RANKED = 20_000
# Those that ``table_tree`` reads: every two of them are a distance.
_PAIRED = 1000
_CHUNK = 100


class Observed(NamedTuple):
    """The condition, biological repeat and field of each observation."""

    condition: np.ndarray
    repeat: np.ndarray
    field: np.ndarray


class Tree(NamedTuple):
    """An average-linkage tree: its ``links`` (scipy's), and the ``order`` of its leaves."""

    links: np.ndarray
    order: list[int]


@dataclass(frozen=True)
class Similarity:
    """The conditions compared: square arrays in the order of ``conditions`` (``distance``, the
    exploratory ``p``, the reproducible ``p_repeats``, the ``repeats`` that hold both, ``through``:
    compared through the control), the ``tree`` with each branch's ``support``, the conditions
    left out (``apart``), and how many ``features`` and ``groups`` of them were read."""

    conditions: list[Any]
    distance: np.ndarray
    p: np.ndarray
    p_repeats: np.ndarray
    repeats: np.ndarray
    through: np.ndarray
    tree: Tree
    support: np.ndarray
    apart: list[Any]
    features: int
    groups: int

    def pairs(self) -> list[tuple[int, int]]:
        """The pairs that one repeat holds, the closest first."""
        held = [p for p in combinations(range(len(self.conditions)), 2) if not self.through[p]]
        return sorted(held, key=lambda pair: self.distance[pair])

    def reproducible(self) -> tuple[int, int]:
        """How many pairs are reproducibly different, and how many were tested."""
        tested = [p for pair in self.pairs() if np.isfinite(p := self.p_repeats[pair])]
        return sum(p <= ALPHA for p in tested), len(tested)

    @property
    def trusted(self) -> list[bool]:
        """The branches to trust; the last one holds every condition and says nothing."""
        last = len(self.support) - 1
        return [bool(share >= TRUSTED and k < last) for k, share in enumerate(self.support)]

    def table(self) -> pd.DataFrame:
        """Every pair, the most similar first."""
        rows = [
            {
                "condition": self.conditions[i],
                "other_condition": self.conditions[j],
                "distance_sd": self.distance[i, j],
                "shared_repeats": self.repeats[i, j],
                "through_control": bool(self.through[i, j]),
                "p_exploratory": self.p[i, j],
                "p_repeats": self.p_repeats[i, j],
            }
            for i, j in combinations(range(len(self.conditions)), 2)
        ]
        return pd.DataFrame(rows).sort_values("distance_sd", kind="stable")


def _tree(distances: np.ndarray) -> Tree:
    links = linkage(squareform(distances, checks=False), "average")
    return Tree(links, [int(i) for i in dendrogram(links, no_plot=True)["leaves"]])


def scaled(
    values: np.ndarray, condition: np.ndarray, repeat: np.ndarray, control: Any
) -> np.ndarray:
    """``values`` (observations by features) on the control's scale in each repeat (see the
    module); NaN where the scale has no spread."""
    out = np.full(values.shape, np.nan)
    for name in np.unique(repeat):
        here = np.flatnonzero(repeat == name)
        block, own = values[here], condition[here] == control
        if own.sum() > 1:
            centre, spread = column_spreads(block[own])
        else:
            centre, residual = np.nanmean(block, axis=0), block.copy()
            for one in np.unique(condition[here]):
                mine = condition[here] == one
                residual[mine] -= np.nanmean(block[mine], axis=0)
            spread = np.nanstd(residual, axis=0)
        none = spread_is_zero_at(spread, np.nanmean(np.abs(block), axis=0))
        out[here] = (block - centre) / np.where(none, np.nan, spread)
    return out


def feature_tree(z: np.ndarray, random_state: int = 0) -> Tree:
    """The features (columns of ``z``, two or more) joined by their rank correlation, whatever
    its sign."""
    return _tree(1.0 - np.abs(rank_correlations(_drawn(z, _RANKED, random_state))))


def _drawn(z: np.ndarray, most: int, random_state: int) -> np.ndarray:
    """The rows of ``z``, a seeded sample of them past ``most``."""
    if len(z) <= most:
        return z
    rows = resample_indices(len(z), 1, np.random.default_rng(random_state))[0][:most]
    return z[np.sort(rows)]


def table_tree(
    z: np.ndarray, tables: Sequence[Sequence[int]], random_state: int = 0
) -> Tree | None:
    """The ``tables`` (the column numbers of each, two or more) joined by how alike they place
    the observations (see the module); ``None`` when one has no column with every value, or with
    fewer than three observations."""
    usable = np.isfinite(z).all(axis=0)
    held = [np.asarray(columns)[usable[columns]] for columns in tables]
    if not all(map(len, held)) or len(z) < 3:
        return None
    z = _drawn(z, _PAIRED, random_state)
    distances = np.column_stack([pdist(z[:, columns]) for columns in held])
    return _tree(1.0 - rank_correlations(distances))


def feature_groups(tree: Tree) -> np.ndarray:
    """The group of each feature: those joined at a correlation of about ``ALIKE`` or more."""
    return fcluster(tree.links, 1.0 - ALIKE, "distance")


def feature_weights(z: np.ndarray, tables: Tables, random_state: int = 0) -> tuple[np.ndarray, int]:
    """Each column's weight in the squared distance (they sum to 1), and how many groups there
    are; ``tables``: the column numbers of each feature table, none empty."""
    weights, found, sharing = np.zeros(z.shape[1]), 0, tables.sharing()
    counted = sum(1.0 / n for n in sharing.values())
    for name, columns in tables.items():
        index = np.asarray(columns, dtype=int)
        groups = (
            feature_groups(feature_tree(z[:, index], random_state))
            if len(index) > 1
            else np.ones(len(index), dtype=int)
        )
        sizes = np.bincount(groups)
        held = int((sizes > 0).sum())
        weights[index] = 1.0 / sizes[groups] / held / sharing[name] / counted
        found += held
    return weights, found


class _Fields(NamedTuple):
    """Each field's sum of the weighted features and its count of values (one row a field), its
    condition and repeat as numbers, and how many of these there are."""

    sums: np.ndarray
    counts: np.ndarray
    condition: np.ndarray
    repeat: np.ndarray
    conditions: int
    repeats: int

    def of(self, condition: int, repeat: int) -> np.ndarray:
        """The rows of the fields of ``condition`` in ``repeat``."""
        return np.flatnonzero((self.condition == condition) & (self.repeat == repeat))

    def means(self, draws: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """The mean observation of each of ``draws`` (how often each field of ``rows`` counts)."""
        held = draws @ self.counts[rows]
        summed = draws @ self.sums[rows]
        return np.divide(summed, held, out=np.full(summed.shape, np.nan), where=held > 0)


def _fields(
    z: np.ndarray, condition: np.ndarray, repeat: np.ndarray, field: np.ndarray, names: list[Any]
) -> _Fields:
    codes = np.unique(field, return_inverse=True)[1].reshape(-1)
    seen = np.isfinite(z)
    sums, counts = (np.zeros((codes.max() + 1, z.shape[1])) for _ in range(2))
    np.add.at(sums, codes, np.where(seen, z, 0.0))
    np.add.at(counts, codes, seen)
    first = np.unique(codes, return_index=True)[1]
    place = {name: i for i, name in enumerate(names)}
    own = np.array([place.get(c, -1) for c in condition[first]])
    repeats, numbers = np.unique(repeat[first], return_inverse=True)
    return _Fields(sums, counts, own, numbers.reshape(-1), len(names), len(repeats))


def _lengths(shift: np.ndarray) -> np.ndarray:
    """The length of each row; a feature without a value on one side adds nothing."""
    return np.sqrt(np.nansum(np.square(shift), axis=-1))


class _Pair(NamedTuple):
    distance: float
    p: float
    p_repeats: float
    chance: np.ndarray  # one for each repeat shared, or one through the control


def _pair(fields: _Fields, i: int, j: int, shared: Sequence[int], n: int, rng: Any) -> _Pair:
    """Conditions ``i`` and ``j`` in the repeats ``shared`` (see the module)."""
    rows = np.flatnonzero(np.isin(fields.repeat, shared) & np.isin(fields.condition, (i, j)))
    side, repeat = (fields.condition[rows] == i).astype(int), fields.repeat[rows]
    labels = permuted_within(side.astype(float), repeat, n, rng)
    lengths = np.empty((n + 1, len(shared)))
    for k, number in enumerate(shared):
        mine = repeat == number
        drawn = labels[:, mine]
        lengths[:, k] = _lengths(
            fields.means(drawn, rows[mine]) - fields.means(1.0 - drawn, rows[mine])
        )
    seen, chance = lengths[0], lengths[1:].mean(axis=0)
    p = float("nan")
    if assignments(side, repeat) >= MIN_ASSIGNMENTS:
        p = monte_carlo_p(count_at_least(lengths[1:].mean(axis=1), float(seen.mean())), n)
    distance = float(np.maximum(seen - chance, 0.0).mean())
    return _Pair(distance, p, _repeat_p(seen, chance), chance)


def _repeat_p(seen: np.ndarray, chance: np.ndarray) -> float:
    """The one-sided t-test that log(``seen`` / ``chance``) is above 0; NaN when it cannot be
    made."""
    if len(seen) < MIN_REPEATS or not ((seen > 0) & (chance > 0)).all():
        return float("nan")
    ratio = np.log(seen / chance)
    both_sides = paired_t(ratio)
    return both_sides / 2 if ratio.mean() > 0 else 1.0 - both_sides / 2


def furthest(
    z: np.ndarray, condition: np.ndarray, field: np.ndarray, names: Sequence[Any], most: int
) -> list[Any]:
    """The ``most`` of ``names`` whose mean field lies furthest from the control (0 in ``z``),
    less what the spread of its fields gives; in the order of ``names``."""
    far, fields = {}, _fields(z, condition, condition, field, list(names))
    for i, name in enumerate(names):
        rows = np.flatnonzero(fields.condition == i)
        means = fields.means(np.eye(len(rows)), rows)
        centre, sd = column_spreads(means) if len(means) > 1 else (means[0], np.inf)
        far[name] = np.nansum(np.square(centre)) - np.nansum(np.square(sd)) / len(means)
    kept = sorted(names, key=lambda name: -far[name])[:most]
    return [name for name in names if name in kept]


Links = Mapping[tuple[int, int], Sequence[int]]


def _linked(fields: _Fields, control: int) -> tuple[list[int], dict[tuple[int, int], list[int]]]:
    """The conditions kept, and for each pair the repeats that hold both (none: compared through
    ``control``, -1 without one). The condition with the fewest links goes first, until every
    pair has one."""
    held = [
        {r for r in range(fields.repeats) if len(fields.of(c, r)) >= MIN_FIELDS}
        for c in range(fields.conditions)
    ]
    both = {(i, j): sorted(held[i] & held[j]) for i, j in combinations(range(fields.conditions), 2)}

    def linked(i: int, j: int) -> bool:
        if both[i, j]:
            return True
        return control not in (-1, i, j) and bool(
            held[i] & held[control] and held[j] & held[control]
        )

    kept = list(range(fields.conditions))
    while True:
        missing = dict.fromkeys(kept, 0)
        for i, j in combinations(kept, 2):
            if not linked(i, j):
                missing[i], missing[j] = missing[i] + 1, missing[j] + 1
        worst = max(kept, key=lambda c: (missing[c], c != control, c), default=None)
        if worst is None or not missing[worst]:
            return kept, {pair: both[pair] for pair in combinations(kept, 2)}
        kept.remove(worst)


def _profiles(fields: _Fields, kept: list[int], n: int, rng: Any = None) -> np.ndarray:
    """``n`` profiles, each the mean observation of each condition of ``kept`` and repeat (draw,
    repeat, condition, feature): its fields drawn again with ``rng``, as they are without."""
    out = np.full((n, fields.repeats, len(kept), fields.sums.shape[1]), np.nan)
    for k, condition in enumerate(kept):
        for number in range(fields.repeats):
            rows = fields.of(condition, number)
            if len(rows) < MIN_FIELDS:
                continue
            draws = np.ones((n, len(rows)))
            if rng is not None:
                draws = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=n)
            out[:, number, k] = fields.means(draws.astype(float), rows)
    return out


def _over_repeats(profiles: np.ndarray, condition: int) -> np.ndarray:
    """A condition's mean profile over the repeats that hold it, one row a draw."""
    held = ~np.isnan(profiles[0, :, condition]).all(axis=1)
    return profiles[:, held, condition].mean(axis=1)


def _through(fields: _Fields, kept: list[int], links: Links, rng: Any) -> dict:
    """The pairs never in one repeat: their mean profiles over their own repeats, each on the
    control's scale; chance is how far the difference moves when the fields are drawn again."""
    pairs = [pair for pair, shared in links.items() if not shared]
    if not pairs:
        return {}
    place = {c: k for k, c in enumerate(kept)}
    once = _profiles(fields, kept, 1)
    drawn = _profiles(fields, kept, 4 * _CHUNK, rng)
    found = {}
    for i, j in pairs:
        shift = _over_repeats(once, place[i]) - _over_repeats(once, place[j])
        moved = _over_repeats(drawn, place[i]) - _over_repeats(drawn, place[j]) - shift
        chance = float(_lengths(moved).mean())
        far = max(float(_lengths(shift)[0]) - chance, 0.0)
        found[i, j] = _Pair(far, float("nan"), float("nan"), np.array([chance]))
    return found


def _branches(links: np.ndarray) -> list[frozenset[int]]:
    """The leaves under each branch of a tree."""
    under = {i: frozenset([i]) for i in range(len(links) + 1)}
    for k, (a, b, *_rest) in enumerate(links):
        under[len(links) + 1 + k] = under[int(a)] | under[int(b)]
    return [under[len(links) + 1 + k] for k in range(len(links))]


def _support(
    fields: _Fields, kept: list[int], links: Links, found: Mapping, tree: Tree, n: int, rng: Any
) -> np.ndarray:
    """How often each branch of ``tree`` comes back in ``n`` trees of fields drawn again; each
    draw adds chance once more, so it is taken off twice."""
    place, real = {c: k for k, c in enumerate(kept)}, _branches(tree.links)
    hits = np.zeros(len(real))
    for start in range(0, n, _CHUNK):
        profiles = _profiles(fields, kept, min(_CHUNK, n - start), rng)
        drawn = np.zeros((len(profiles), len(kept), len(kept)))
        for (i, j), shared in links.items():
            a, b = place[i], place[j]
            if shared:
                lengths = _lengths(profiles[:, shared, a] - profiles[:, shared, b])
            else:
                lengths = _lengths(_over_repeats(profiles, a) - _over_repeats(profiles, b))[:, None]
            clean = np.maximum(lengths**2 - 2 * found[i, j].chance ** 2, 0.0)
            drawn[:, a, b] = drawn[:, b, a] = np.sqrt(clean).mean(axis=1)
        for one in drawn:
            here = set(_branches(linkage(squareform(one, checks=False), "average")))
            hits += [branch in here for branch in real]
    return hits / n


def condition_similarity(
    z: np.ndarray,
    observed: Observed,
    *,
    conditions: Sequence[Any],
    control: Any = None,
    tables: Tables | None = None,
    permutations: int = PERMUTATIONS,
    redraws: int = REDRAWS,
    random_state: int = 0,
) -> Similarity | None:
    """The distances, tests and tree of ``conditions`` (see the module) from the ``scaled``
    observations ``z`` and what was ``observed`` in them; ``None`` when fewer than
    ``MIN_CONDITIONS`` of them can be compared, or no feature has a spread."""
    names, (condition, repeat, field) = list(conditions), observed
    usable = np.isfinite(z).any(axis=0)
    for name in np.unique(repeat):
        usable &= np.isfinite(z[repeat == name]).any(axis=0)
    tables = tables or Tables({"": range(z.shape[1])}, named=())
    tables = tables.placed({c: c for c in np.flatnonzero(usable)})
    if not tables or len(names) < MIN_CONDITIONS:
        return None
    weights, groups = feature_weights(z, tables, random_state)
    read = weights > 0
    fields = _fields(z[:, read] * np.sqrt(weights[read]), condition, repeat, field, names)
    kept, links = _linked(fields, names.index(control) if control in names else -1)
    if len(kept) < MIN_CONDITIONS:
        return None
    rng = group_rng(random_state, {"question": "similarity"})
    found = _through(fields, kept, links, rng)
    for (i, j), shared in links.items():
        if shared:
            found[i, j] = _pair(fields, i, j, shared, permutations, rng)
    square = {key: np.full((len(kept),) * 2, np.nan) for key in ("distance", "p", "p_repeats")}
    np.fill_diagonal(square["distance"], 0.0)
    repeats = np.zeros((len(kept),) * 2, dtype=int)
    for a, b in combinations(range(len(kept)), 2):
        pair = kept[a], kept[b]
        repeats[a, b] = repeats[b, a] = len(links[pair])
        for key, values in square.items():
            values[a, b] = values[b, a] = getattr(found[pair], key)
    tree = _tree(square["distance"])
    support = _support(fields, kept, links, found, tree, redraws, rng)
    through = (repeats == 0) & ~np.eye(len(kept), dtype=bool)
    apart = [name for i, name in enumerate(names) if i not in kept]
    ordered = [names[i] for i in kept]
    return Similarity(
        ordered, **square, repeats=repeats, through=through, tree=tree, support=support,
        apart=apart, features=int(read.sum()), groups=groups,
    )  # fmt: skip


__all__ = [
    "ALIKE",
    "MIN_CONDITIONS",
    "TRUSTED",
    "Observed",
    "Similarity",
    "Tree",
    "condition_similarity",
    "feature_groups",
    "feature_tree",
    "furthest",
    "scaled",
    "table_tree",
]
