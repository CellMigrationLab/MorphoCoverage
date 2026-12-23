"""The scores compared (PLAN.md, section 1), each per condition against the control (code 0).

``neighbour``, ``energy`` and ``whole_table`` run the package's own functions, on its own
standardisation (``column``) or on a representation prepared here (``GEOMETRIES``); ``check.py``
shows that the ``column`` values are ``score_parameter_trial``'s. ``map`` uses copairs (BSD-3) and
``classifier`` scikit-learn (BSD-3).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
from copairs.compute import average_precision
from copairs.map.normalization import expected_ap
from numba import njit
from scipy.linalg import eigh
from sklearn.covariance import ledoit_wolf

from morphocoverage.sampling_unit._trial_methods import (
    Trial,
    energy_values,
    relabelled_whole_table_values,
    scaled,
)
from morphocoverage.sampling_unit.whole_table import _deltas, projections
from morphocoverage.separation import MAX_POINTS, K, _scores, lift

from .simulate import Table

GEOMETRIES = ("column", "raw", "l2", "global", "white")
SCORES = ("neighbour", "energy", "whole_table", "map", "classifier")
# Added after the pilot (REPORT.md, deviations), never eligible to win: ``map`` with its positives
# in the other repeats, as Cell Painting uses it across plates.
EXTRA = ("map_across",)
# The classifier reads at most this many principal components of its training cells.
COMPONENTS = 128
VARIANCE = 0.95


def _plan(table: Table) -> pd.DataFrame:
    repeats = tuple(np.unique(table.repeat))
    conditions = [c for c in np.unique(table.condition) if c != 0]
    rows = [{"condition": c, "reference": 0, "shared": repeats} for c in conditions]
    return pd.DataFrame(rows)


def _trial(table: Table, values: np.ndarray) -> Trial:
    meta = pd.DataFrame({"condition": table.condition, "biological_repeat": table.repeat})
    return Trial(values, table.field, meta, np.ones(values.shape[1]), (K, MAX_POINTS, 0))


def prepared(table: Table, geometry: str) -> np.ndarray:
    """The table's values in one of ``GEOMETRIES``."""
    x = np.asarray(table.values, float)
    if geometry == "raw":
        return x
    if geometry == "column":
        return scaled(x, np.ones(x.shape[1]))
    if geometry == "l2":
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    centred = x.copy()
    for r in np.unique(table.repeat):
        here = table.repeat == r
        centred[here] -= x[here & (table.condition == 0)].mean(axis=0)
    control = centred[table.condition == 0]
    if geometry == "global":
        return x / np.sqrt(np.square(control).sum(axis=1).mean())
    # Principal axes of the control cells, each repeat centred, up to VARIANCE of their variance.
    # From the smaller of the two product matrices: the same axes as an SVD, faster.
    wide = control.shape[1] > len(control)
    size, axes = eigh(control @ control.T if wide else control.T @ control, driver="evd")
    size, axes = np.maximum(size[::-1], 0.0), axes[:, ::-1]
    kept = int(np.searchsorted(np.cumsum(size) / np.sum(size), VARIANCE)) + 1
    size = np.sqrt(size[:kept])
    axes = control.T @ axes[:, :kept] / size if wide else axes[:, :kept]
    return centred @ axes / (size / np.sqrt(len(control)))


def _per_condition(values: list[dict[str, float]]) -> np.ndarray:
    found = pd.DataFrame(values)
    return found.groupby("condition", sort=True)["value"].median().to_numpy()


@njit(cache=True)
def _nearest_shares(
    gram: np.ndarray, squares: np.ndarray, side: np.ndarray, field: np.ndarray, k: int
) -> np.ndarray:
    """Per cell, the share of its ``k`` nearest cells outside its field that are of its side."""
    n = len(side)
    shares, near, who = np.empty(n), np.empty(k), np.empty(k, dtype=np.int64)
    for i in range(n):
        held = 0
        for j in range(n):
            value = squares[i] + squares[j] - 2 * gram[i, j]
            if field[i] == field[j] or (held == k and value >= near[k - 1]):
                continue
            place = held if held < k else k - 1
            while place > 0 and near[place - 1] > value:
                near[place], who[place] = near[place - 1], who[place - 1]
                place -= 1
            near[place], who[place] = value, j
            held = min(held + 1, k)
        shares[i] = np.mean(side[who[:held]] == side[i])
    return shares


def _purity(z: np.ndarray, side: np.ndarray, field: np.ndarray) -> tuple[float, float]:
    """The share of same-condition neighbours and its chance, each averaged by field, then over
    the fields: what ``separation._scores`` gives, compiled (``check.py`` compares them)."""
    code, size = np.unique(field, return_inverse=True, return_counts=True)[1:]
    code = code.astype(np.int64)
    own = np.bincount(side)[side] - size[code]
    k = min(K, int(own.min()))
    squares = np.square(z).sum(axis=1)
    shares = _nearest_shares(z @ z.T, squares, side, code, k)
    chance = own / (len(z) - size[code])
    return tuple(float(np.mean(np.bincount(code, v) / size)) for v in (shares, chance))


def neighbour(table: Table, z: np.ndarray) -> np.ndarray:
    """Score A on the points ``z``: the package's neighbour search and lift, field by field
    (``neighbour_lift`` without its cap, which no design here reaches)."""
    rows = []
    for r in np.unique(table.repeat):
        for c in np.unique(table.condition)[1:]:
            here = (table.repeat == r) & np.isin(table.condition, (0, c))
            if here.sum() > MAX_POINTS:
                raise ValueError("more cells than the package's score reads")
            field, condition = table.field[here], table.condition[here]
            sides = [len(np.unique(field[condition == side])) for side in (0, c)]
            if min(sides) > 1:
                side = (condition == c).astype(np.int64)
                rows.append({"condition": c, "value": lift(*_purity(z[here], side, field))})
                continue
            found = _scores(z[here], condition, field, K, share_ties=False)
            if found is None:
                rows.append({"condition": c, "value": np.nan})
                continue
            # A cell is scored when its condition has another field: all of a side, or none.
            fields = [np.unique(field[condition == side]) for side in (0, c)]
            kept = np.isin(field, np.concatenate([f for f in fields if len(f) > 1]))
            code = np.unique(field[kept], return_inverse=True)[1]
            size = np.bincount(code)
            shares, chance = (np.mean(np.bincount(code, v) / size) for v in found[:2])
            rows.append({"condition": c, "value": lift(shares, chance)})
    return _per_condition(rows)


def field_means(table: Table, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each field's mean of ``z``, with its condition and repeat."""
    order = np.argsort(table.field, kind="stable")
    _, first, size = np.unique(table.field[order], return_index=True, return_counts=True)
    means = np.add.reduceat(z[order], first, axis=0) / size[:, None]
    first = order[first]
    return means, table.condition[first], table.repeat[first]


def energy(table: Table, z: np.ndarray, column: bool) -> np.ndarray:
    """Score B: the package's own on the raw values, or on the field means of ``z``."""
    if column:
        return _per_condition(energy_values(_trial(table, table.values), _plan(table)))
    from morphocoverage.distances import energy_distance

    means, condition, repeat = field_means(table, z)
    return np.array(
        [
            np.median(
                [
                    energy_distance(
                        means[(repeat == r) & (condition == c)],
                        means[(repeat == r) & (condition == 0)],
                    )
                    for r in np.unique(repeat)
                ]
            )
            for c in np.unique(condition)[1:]
        ]
    )


def whole_table(table: Table, z: np.ndarray, column: bool) -> np.ndarray:
    """Score C: the package's own, or the same projection without its per-column scaling."""
    if column:
        found = relabelled_whole_table_values(_trial(table, table.values), _plan(table))
        return np.array([found[key][0] for key in sorted(found)])
    means, condition, repeat = field_means(table, z)
    both = list(np.unique(repeat))
    if len(both) < 2:
        return np.full(len(np.unique(condition)) - 1, np.nan)
    values = []
    for c in np.unique(condition)[1:]:
        kept = np.isin(condition, (0, c))
        side = (condition[kept] == c).astype(int)
        values.append(projections(_deltas(means[kept], repeat[kept], side, both)).mean())
    return np.array(values)


def mean_precision(table: Table, z: np.ndarray, across: bool = False) -> np.ndarray:
    """``map``: a field's average ranks fields of its condition before the control fields of its
    repeat (cosine, each repeat centred on its control's mean); 0 at chance, 1 when perfect. The
    other fields of its condition are its own repeat's or, ``across``, the other repeats'."""
    means, condition, repeat = field_means(table, z)
    for r in np.unique(repeat):
        means[repeat == r] -= means[(repeat == r) & (condition == 0)].mean(axis=0)
    means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    rows = []
    for r in np.unique(repeat):
        control = means[(repeat == r) & (condition == 0)]
        for c in np.unique(condition)[1:]:
            own = means[(repeat == r) & (condition == c)]
            others = means[(repeat != r) & (condition == c)] if across else own
            positives = len(others) - (not across)
            if positives < 1:
                rows.append({"condition": c, "value": np.nan})
                continue
            similar = own @ np.vstack([others, control]).T
            if not across:
                np.fill_diagonal(similar, -np.inf)
            order = np.argsort(-similar, axis=1, kind="stable")[:, : positives + len(control)]
            places = np.nonzero(order < len(others))[1].reshape(len(own), -1)
            precision = float(np.mean(average_precision(places)))
            chance = expected_ap(positives, len(control))
            rows.append({"condition": c, "value": (precision - chance) / (1 - chance)})
    return _per_condition(rows)


def _auc(scores: np.ndarray, positive: np.ndarray, field: np.ndarray) -> float:
    """2 AUC - 1, every field weighing the same whatever its number of cells."""
    weight = 1.0 / np.bincount(field)[field]
    order = np.argsort(scores, kind="stable")
    positive, weight = positive[order], weight[order]
    below = np.cumsum(weight * ~positive)
    total = (weight * positive).sum() * (weight * ~positive).sum()
    return float(2 * (below[positive] * weight[positive]).sum() / total - 1)


def _groups(table: Table) -> np.ndarray:
    """The held-out groups: the repeats, or with one repeat three sets of fields a condition."""
    if len(np.unique(table.repeat)) > 1:
        return table.repeat
    first = np.unique(table.field, return_index=True)[1]
    ids, condition = table.field[first], table.condition[first]
    group = np.empty(table.field.max() + 1, dtype=int)
    for c in np.unique(condition):
        group[ids[condition == c]] = np.arange((condition == c).sum()) % 3
    return group[table.field]


def _spread(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One class's mean and Ledoit-Wolf covariance, shrunk on standardised columns, as
    scikit-learn's ``LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`` does."""
    mean, scale = points.mean(axis=0), points.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    covariance = ledoit_wolf((points - mean) / scale)[0]
    return mean, covariance * scale[:, None] * scale


def classifier(table: Table, z: np.ndarray) -> np.ndarray:
    """``classifier``: each condition against the control, trained on the other groups."""
    return _classified(table, z, [table.field])[0]


def _classified(table: Table, z: np.ndarray, fields: list[np.ndarray]) -> list[np.ndarray]:
    """``classifier`` trained once and read with the cells weighed by each of ``fields``."""
    z = z.copy()
    for r in np.unique(table.repeat):
        here = table.repeat == r
        z[here] -= z[here & (table.condition == 0)].mean(axis=0)
    group, rows, conditions = _groups(table), [], np.unique(table.condition)
    for g in np.unique(group):
        train = group != g
        # Principal axes first: the LDA standardises its columns, so it needs axes that a
        # rotation of the table does not change.
        sample = z[train] - z[train].mean(axis=0)
        wide = z.shape[1] > len(sample)
        gram = sample @ sample.T if wide else sample.T @ sample
        size = len(gram)
        _, axes = eigh(gram, subset_by_index=[max(0, size - COMPONENTS), size - 1])
        if wide:
            axes = sample.T @ axes
            axes /= np.linalg.norm(axes, axis=0)
        points = z @ axes
        spread = {c: _spread(points[train & (table.condition == c)]) for c in conditions}
        for c in conditions[1:]:
            test = ~train & np.isin(table.condition, (0, c))
            moved = spread[c][0] - spread[0][0]
            direction = np.linalg.solve((spread[c][1] + spread[0][1]) / 2, moved)
            told, positive = points[test] @ direction, table.condition[test] == c
            rows.append([c, *(_auc(told, positive, field[test]) for field in fields)])
    found = pd.DataFrame(rows).groupby(0, sort=True).mean()
    return [found[i + 1].to_numpy() for i in range(len(fields))]


def score(
    table: Table, name: str, geometry: str = "column", z: np.ndarray | None = None
) -> np.ndarray:
    """One score per condition; ``z``, the prepared values when already computed."""
    z = prepared(table, geometry) if z is None else z
    column = geometry == "column"
    if name in ("energy", "whole_table"):
        return {"energy": energy, "whole_table": whole_table}[name](table, z, column)
    simple: dict[str, Callable[..., np.ndarray]] = {
        "neighbour": neighbour,
        "map": mean_precision,
        "map_across": partial(mean_precision, across=True),
        "classifier": classifier,
    }
    return simple[name](table, z)


def _summary(table: Table, values: np.ndarray, how: str) -> Table:
    """One row a field: the ``mean`` or ``median`` of its cells, or their mean and SD
    (``mean and spread``)."""
    means, condition, repeat = field_means(table, values)
    if how != "mean":
        by_field = pd.DataFrame(values).groupby(table.field, sort=True)
        if how == "median":
            means = by_field.median().to_numpy()
        else:
            means = np.hstack([means, by_field.std().fillna(0.0).to_numpy()])
    alone = np.arange(len(means))
    return Table(means, condition, repeat, alone, alone)


def unit_scores(
    table: Table, kind: str, scored: dict[tuple[str, str], np.ndarray] | None = None
) -> dict[tuple[str, str, str], np.ndarray]:
    """``neighbour`` and ``classifier`` on the same cells read several ways: each cell, its own
    field left out and fields weighing equally (``cell``, as the package does); each cell, its field
    unknown (``cell, field ignored``); each field as one row, the mean of its cells (``field``),
    their median, their mean and spread, or the mean of the cells already prepared
    (``field, prepared first``: for ``l2``, each cell brought to length 1 before averaging).
    ``scored``: what ``every_score`` gave for this table, if known, holding ``cell`` already."""
    values = np.asarray(table.values, float)
    unknown = replace(table, field=np.arange(len(table.field)))
    ways = {
        "field": _summary(table, values, "mean"),
        "field, median": _summary(table, values, "median"),
        "field, mean and spread": _summary(table, values, "mean and spread"),
    }
    found = {}
    for geometry in ("raw", "l2") if kind == "embedding" else ("column",):
        z = prepared(table, geometry)
        known = None if scored is None else scored["neighbour", geometry]
        found["cell", "neighbour", geometry] = neighbour(table, z) if known is None else known
        found["cell, field ignored", "neighbour", geometry] = neighbour(unknown, z)
        both = _classified(table, z, [table.field, unknown.field])
        (
            found["cell", "classifier", geometry],
            found["cell, field ignored", "classifier", geometry],
        ) = both
        first = _summary(table, z, "mean")
        points = {unit: (read, prepared(read, geometry)) for unit, read in ways.items()}
        points["field, prepared first"] = (first, first.values)
        for unit, (read, z) in points.items():
            for name in ("neighbour", "classifier"):
                found[unit, name, geometry] = score(read, name, geometry, z)
    return found


def every_score(table: Table, kind: str) -> dict[tuple[str, str], np.ndarray]:
    """Every score in every geometry of ``kind`` (named features: ``column`` only)."""
    found = {}
    for geometry in GEOMETRIES if kind == "embedding" else GEOMETRIES[:1]:
        z = prepared(table, geometry)
        for name in (*SCORES, *EXTRA):
            if geometry == "global" and name in ("neighbour", "map", "map_across", "classifier"):
                # One factor changes neither ranks, nor cosines, nor standardised axes.
                found[name, geometry] = found[name, "raw"]
            else:
                found[name, geometry] = score(table, name, geometry, z)
    return found


__all__ = ["EXTRA", "GEOMETRIES", "SCORES", "every_score", "prepared", "score", "unit_scores"]
