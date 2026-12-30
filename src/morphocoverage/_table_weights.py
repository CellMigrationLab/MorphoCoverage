"""The weights of the feature tables in the combined space (private; ``feature_tables``).

A ``Tables`` holds the columns of each table of a space and which tables are of ``named`` features,
so the two sides go wherever the tables go: the maps, the closest neighbours, the groups, the
similarity of the conditions and the label check read the same weights.

- ``mfa_weights``: every table, robustly standardised, is divided by its own first singular value
  over ``sqrt(n - 1)``, as in multiple factor analysis (MFA), so its first axis has variance 1
  whatever its number of columns, their correlation and the order of the tables (owner,
  2026-10-06, audit 8).
- ``Tables.sharing``: with tables on both sides, the named features count for one half and all
  the other tables together for the other half; the models of a side share it equally (owner, 30
  December 2026). With one side only, every model counts the same. The tables that ``models``
  says are versions of one model (other settings) share the weight of that one model.
  ``Tables.weighted`` puts given shares in the place of this rule (``try_table_weights``).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np


class Tables(dict[str, tuple[Any, ...]]):
    """The columns of each table of a space, by its name; ``named``: the tables of named
    features; ``models``: the model of each table that is a version of one; ``shares``: each
    table's share of the space, in the place of the rule of ``sharing`` (empty: the rule)."""

    def __init__(
        self,
        columns: Mapping[str, Sequence[Any]],
        *,
        named: Collection[str],
        models: Mapping[str, str] | None = None,
        shares: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__({name: tuple(held) for name, held in columns.items()})
        self.named = frozenset(named)
        self.models = dict(models or {})
        self.shares = dict(shares or {})

    def placed(self, place: Mapping[Any, Any]) -> Tables:
        """The same tables with ``place[c]`` for each column ``c``: a column without a place is
        left out, and so is a table without any."""
        found = {n: tuple(place[c] for c in held if c in place) for n, held in self.items()}
        held = {name: columns for name, columns in found.items() if columns}
        return Tables(held, named=self.named, models=self.models, shares=self.shares)

    def weighted(self, shares: Mapping[str, float]) -> Tables:
        """The same tables with these ``shares`` (a table that is not named has none)."""
        return Tables(self, named=self.named, models=self.models, shares=shares)

    def sharing(self) -> dict[str, float]:
        """By how many the weight of a side is divided for each table: the models of its side (1
        when there is one side only) times the versions of its own model; with ``shares``, 1 over
        the table's share (infinite, so a weight of 0, without one)."""
        if self.shares:
            held = {name: self.shares.get(name, 0.0) for name in self}
            return {name: 1.0 / share if share > 0 else np.inf for name, share in held.items()}
        model = {name: (name in self.named, self.models.get(name, name)) for name in self}
        versions = Counter(model.values())
        sides = Counter(side for side, _ in versions)
        return {
            name: (sides[held[0]] if len(sides) > 1 else 1) * versions[held]
            for name, held in model.items()
        }


# The first singular values already computed (``_first_singular``), by the digest of the values.
_SINGULAR: dict[tuple[Any, ...], float] = {}
_MAX_SINGULAR = 1024


def _first_singular(part: np.ndarray) -> float:
    """The first singular value of ``part``, kept for the length of the program: a report
    weighs the same wide table for its maps, its groups and its separation, seconds each time.

    It is kept under the SHA-256 of every value of ``part``, read again at each call (and its
    shape and type), never under the table: a table changed in place has another digest and is
    computed. Only the number is kept, never the values."""
    key = (part.shape, part.dtype.str, hashlib.sha256(np.ascontiguousarray(part)).digest())
    found = _SINGULAR.get(key)
    if found is None:
        found = float(np.linalg.svd(part, compute_uv=False)[0])
        if len(_SINGULAR) >= _MAX_SINGULAR:
            _SINGULAR.clear()
        _SINGULAR[key] = found
    return found


def mfa_weights(
    z: np.ndarray, features: Sequence[str], blocks: Mapping[str, Sequence[str]]
) -> np.ndarray:
    """Each column's weight in the combined space (see the module): ``z`` holds the robustly
    standardised ``features``, ``blocks`` each table's columns (a mapping that is not a
    ``Tables`` holds tables of one side). With two tables or more, a table is weighted
    ``sqrt(n - 1)`` over the first singular value of its columns centred on their means, then
    divided by the square root of what ``Tables.sharing`` gives; with one, nothing is
    weighted. A column of no table, or of a table without variance, keeps 1."""
    weights = np.ones(len(features))
    tables = blocks if isinstance(blocks, Tables) else Tables(blocks, named=())
    tables = tables.placed({f: i for i, f in enumerate(features)})
    if len(tables) < 2:
        return weights
    sharing = tables.sharing()
    for name, columns in tables.items():
        index = list(columns)
        part = z[:, index] - z[:, index].mean(axis=0)
        singular = _first_singular(part) if len(z) else 0.0
        if singular > 0:
            weights[index] = np.sqrt(len(z) - 1) / singular / np.sqrt(sharing[name])
    return weights


def table_shares(
    loadings: np.ndarray, features: Sequence[str], blocks: Mapping[str, Sequence[str]]
) -> dict[str, list[float]]:
    """Each table's share of each principal axis: the sum of its columns' squared loadings
    (``loadings``: one row per feature, one column per axis, each axis of unit length)."""
    position = {f: i for i, f in enumerate(features)}
    shares = {}
    for name, columns in blocks.items():
        index = [position[c] for c in columns if c in position]
        shares[name] = [float(np.square(loadings[index, axis]).sum()) for axis in range(2)]
    return shares
