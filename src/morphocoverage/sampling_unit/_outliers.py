"""The distances behind ``clustering.unusual_objects`` (private).

A reference sample of up to ``per_fov`` complete observations per reference
field (drawn in a canonical order, so the tables' row order never changes
it), standardized on that sample; the score of an observation is its mean
Euclidean distance to the ``k`` nearest reference observations. The
threshold is calibrated leaving out one reference group at a time (each
reference observation scored against the other reference groups, each tested
observation against all reference groups but one, drawn at random, so both
see an equally dense reference), or, with a single reference group, one
reference field at a time, tested observations included. Calibration and
scoring leave a group (field) out with the same distribution, uniform over
the groups (fields): in the threshold, the scores of each left-out group
weigh the same whatever its observations, a weighted quantile
(``_weighted_quantile``, ``np.quantile`` itself when the groups are of one
size). The simulation behind the choice is in ``unusual``'s docstring.

Shared-private: ``reference_group``, ``reference_sample``, ``score`` and the calibration labels
``LEAVE_ONE_GROUP_OUT`` and ``LEAVE_ONE_FIELD_OUT`` are used by ``clustering``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from .._identity import row_keys
from ..schema import ValidatedInput, canonical_fields, fov_positions
from ..transforms import Standardize
from ._text_bank import section

TEXT = section("states").outliers

LEAVE_ONE_GROUP_OUT = "leave-one-group-out"
LEAVE_ONE_FIELD_OUT = "leave-one-field-out (a single reference group)"
MANY_UNITS = 20  # from this many groups (fields), one tree for all of them is faster


def _by_values(matrix: np.ndarray) -> np.ndarray:
    """Row positions of ``matrix`` sorted by their values (lexicographic, first column first)."""
    if not len(matrix):
        return np.empty(0, dtype=np.int64)
    return np.lexsort(matrix.T[::-1])


class ReferenceGroup(NamedTuple):
    """One reference group, read once: its sorted FOV keys, and the complete observations of each
    of its fields, sorted by value, in the canonical order of the fields (``order``: their rows)."""

    keys: list[Any]
    order: list[int]
    fields: list[np.ndarray]


def reference_group(data: ValidatedInput) -> ReferenceGroup:
    """``data`` as ``reference_sample`` draws from it, whatever the row order of the tables."""
    order, matrix = canonical_fields(data), data.feature_matrix()
    positions = fov_positions(data, data.fovs)
    complete = ~np.isnan(matrix).any(axis=1)
    members = [matrix[(positions == j) & complete] for j in order]
    keys = row_keys(data.fovs.iloc[order], list(data.fov_key))
    return ReferenceGroup(keys, list(order), [rows[_by_values(rows)] for rows in members])


def reference_sample(
    groups: Sequence[ReferenceGroup], per_fov: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up to ``per_fov`` complete observations of every reference FOV, their FOV and group ids.

    The draw walks the groups in a canonical order (by their sorted FOV keys), and each group's
    fields and observations in theirs, so the row order of the tables never changes which
    observations are drawn.
    """
    rows, fov_ids, group_ids, offset = [], [], [], 0
    # Group ids are canonical ranks, so the left-out group each tested object gets is too.
    for rank, group in enumerate(sorted(groups, key=lambda group: group.keys)):
        for row, members in zip(group.order, group.fields, strict=True):
            if len(members) > per_fov:
                members = members[np.sort(rng.choice(len(members), size=per_fov, replace=False))]
            rows.append(members)
            fov_ids.append(np.full(len(members), offset + row))
            group_ids.append(np.full(len(members), rank))
        offset += len(group.order)
    return np.concatenate(rows), np.concatenate(fov_ids), np.concatenate(group_ids)


def _mean_distance(tree: cKDTree, points: np.ndarray, k: int, workers: int) -> np.ndarray:
    """The mean distance of each point to its ``k`` nearest objects of ``tree``, searched by so
    many ``workers`` (threads; the distances are the same with any number)."""
    if not len(points):
        return np.empty(0)
    distance, _ = tree.query(points, k=k, workers=workers)
    return np.asarray(distance).reshape(len(points), k).mean(axis=1)


def _without_own(
    ref: np.ndarray, ids: np.ndarray, points: np.ndarray, own: np.ndarray, k: int, workers: int
) -> np.ndarray:
    """The mean distance of each point to its ``k`` nearest objects of ``ref`` outside its ``own``
    unit (``ids``: the unit of each object of ``ref``).

    With many units, one tree and a few more neighbours answer nearly every point; the points left
    get a tree without their unit, one at a time, so a million cells fit in memory.
    """
    scores, left = np.empty(len(points)), np.arange(len(points))
    more = min(4 * k, len(ref))
    if len(points) and len(np.unique(ids)) >= MANY_UNITS:
        distance, index = cKDTree(ref).query(points, k=more, workers=workers)
        other = ids[np.asarray(index).reshape(-1, more)] != own[:, None]
        nearest = other & (np.cumsum(other, axis=1) <= k)
        found = nearest.sum(axis=1) == k
        kept = np.asarray(distance).reshape(-1, more)[found][nearest[found]]
        scores[found], left = kept.reshape(-1, k).mean(axis=1), np.flatnonzero(~found)
    for unit in np.unique(own[left]):
        chosen = left[own[left] == unit]
        scores[chosen] = _mean_distance(cKDTree(ref[ids != unit]), points[chosen], k, workers)
    return scores


def _leave_one_unit_out(
    ref: np.ndarray,
    ids: np.ndarray,
    tested: np.ndarray,
    k: int,
    rng: np.random.Generator,
    unit: str,
    workers: int,
) -> tuple[np.ndarray, np.ndarray] | str:
    """Reference and tested scores, each against the reference with one ``unit`` left out: a
    reference group, or a field when there is a single group (``ids``: the unit of each object).

    A reference object is scored against the other units; a tested object
    against the reference without one unit, drawn uniformly, so both
    see as many units (as dense a reference) and their scores are
    alike when the tested group is like a reference group.
    """
    units, sizes = np.unique(ids, return_counts=True)
    if len(ref) - int(sizes.max()) < k:
        return TEXT["few reference"].format(k=k, unit=unit)
    # Drawn in the order of the tested values, so the row order never changes them;
    # identical observations share one draw, since their order is the row order.
    distinct, of_row = np.unique(tested, axis=0, return_inverse=True)
    own = units[rng.integers(0, len(units), size=len(distinct))[of_row.reshape(-1)]]
    reference_scores = _without_own(ref, ids, ref, ids, k, workers)
    return reference_scores, _without_own(ref, ids, tested, own, k, workers)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """The ``q`` quantile of ``values`` weighted by ``weights``.

    ``np.quantile``'s linear interpolation, each sorted value placed at
    ``(S_i - w_i) / (S_n - w_n)`` with ``S`` the cumulative weights: with equal
    weights that is ``(i - 1) / (n - 1)``, ``np.quantile`` itself.
    """
    if np.all(weights == weights[0]):
        return float(np.quantile(values, q))
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    positions = (cumulative - weights[order]) / (cumulative[-1] - weights[order][-1])
    return float(np.interp(q, positions, values[order]))


def score(
    reference: np.ndarray,
    fov_ids: np.ndarray,
    group_ids: np.ndarray,
    tested: np.ndarray,
    k: int,
    quantile: float,
    rng: np.random.Generator,
    names: Sequence[str] | None = None,
    weights: np.ndarray | None = None,
    workers: int = 1,
) -> tuple[np.ndarray, float, dict[str, Any], str] | str:
    """Scores of ``tested``, the threshold, the fitted state and how it was calibrated.

    The threshold is the ``1 - quantile`` quantile of reference objects scored
    against the other reference groups, each group's scores weighing the same,
    the tested objects being scored against all reference groups but one, drawn
    uniformly (``_leave_one_unit_out``); with a single reference group, the
    same with its fields. ``names`` are the feature
    columns, so a reason (a constant feature) names them; ``weights`` multiply the standardised
    features, a fixed weight per feature; ``workers``: the threads of the search.
    """
    columns = tuple(names) if names is not None else tuple(map(str, range(reference.shape[1])))
    fitted = Standardize().fit_matrix(reference, columns)
    if isinstance(fitted, str):
        return fitted
    state, _ = fitted
    ref = Standardize().apply_matrix(state, reference)
    complete = ~np.isnan(tested).any(axis=1)
    points = Standardize().apply_matrix(state, tested[complete])
    if weights is not None:
        ref, points = ref * weights, points * weights
    several = len(np.unique(group_ids)) > 1
    unit_ids = group_ids if several else fov_ids
    unit = "group" if several else "field"
    scored = _leave_one_unit_out(ref, unit_ids, points, k, rng, unit, workers)
    if isinstance(scored, str):
        return scored
    reference_scores, tested_scores = scored
    # Every left-out group (field) weighs the same in the calibration, as in the tested draw.
    units = np.unique(unit_ids, return_inverse=True)[1].reshape(-1)
    weights = 1.0 / np.bincount(units)[units]
    threshold = _weighted_quantile(reference_scores, weights, 1 - quantile)
    scores = np.full(len(tested), np.nan)
    scores[complete] = tested_scores
    calibration = LEAVE_ONE_GROUP_OUT if several else LEAVE_ONE_FIELD_OUT
    return scores, threshold, state, calibration
