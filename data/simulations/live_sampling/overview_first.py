"""Mode B: an overview at low resolution, then the fields or cells to image (PROTOCOL.md).

A choice sees the overview of the whole well (``Overview``), never a high-resolution value, and
gives the ``k`` fields or cells to image.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from decisions import scout
from decisions.runner import Method, Module
from decisions.tissue import Imaged
from sklearn.cluster import kmeans_plusplus

from .samples import EFFECT, NICHE, STRONG, Experiment, cells_in, field_map, judged, points

MARKER = 4.0  # how far the low-resolution marker of a rare cell stands out, in SD, when well seen


class Overview(NamedTuple):
    """What the scan shows of every candidate: its place and its features (mean 0, SD 1)."""

    xy: np.ndarray
    features: np.ndarray


def _scan(well: Imaged, p: dict[str, Any], rng: np.random.Generator) -> dict[str, Overview]:
    """The overview of the fields and of the cells of one well."""
    seen, n, fields = p["seen"], len(well.at), well.spec.positions**2
    place = np.column_stack(np.unravel_index(np.arange(fields), (well.spec.positions,) * 2))
    share = well.spec.feature_share + p["field_sd"] ** 2
    other = np.sqrt(share) * field_map(well, rng)[well.at] + np.sqrt(1 - share) * rng.normal(size=n)
    own = (well.feature - well.feature.mean()) / well.feature.std()
    marker = seen * MARKER * well.labels + rng.normal(size=n)
    if p.get("artefact"):
        size, height = scout.ARTEFACT
        distance = np.hypot(*(place - place[rng.integers(fields)]).T)
        marker += height * np.isin(well.at, np.argsort(distance)[: round(size * fields)])
    count = np.maximum(np.bincount(well.at, minlength=fields), 1)
    cells = np.column_stack(
        [seen * own + np.sqrt(1 - seen**2) * other, marker, np.log(count)[well.at]]
    )
    of_fields = np.column_stack([np.bincount(well.at, c, fields) / count for c in cells.T])
    inside = place[well.at] + rng.random((n, 2))
    return {
        "fields": Overview(place.astype(float), _standard(of_fields)),
        "cells": Overview(inside, _standard(cells)),
    }


def _standard(table: np.ndarray) -> np.ndarray:
    return (table - table.mean(axis=0)) / table.std(axis=0)


class Scanned(Experiment):
    """An experiment with the overview of every well."""

    def __init__(self, params: dict[str, Any], rng: np.random.Generator) -> None:
        super().__init__(params, rng)
        self.scans = [_scan(w, self.params, rng) for w in self.wells]


Choice = Callable[[Imaged, Overview, int, np.random.Generator], np.ndarray]


def equal_shares(table: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """One row at random from each of ``k`` groups of equal size, made by cutting ``table`` again
    and again across its widest column."""
    groups, picked = [(np.arange(len(table)), k)], []
    while groups:
        rows, parts = groups.pop()
        if parts == 1:
            picked.append(rng.choice(rows))
            continue
        rows = rows[np.argsort(table[rows, table[rows].std(axis=0).argmax()])]
        cut = round(len(rows) * (parts // 2) / parts)
        groups += [(rows[:cut], parts // 2), (rows[cut:], parts - parts // 2)]
    return np.array(picked)


def _whole_range(well: Imaged, seen: Overview, k: int, rng: np.random.Generator) -> np.ndarray:
    return kmeans_plusplus(seen.features, k, random_state=int(rng.integers(2**31)))[1]


def _scored(policy: scout.Policy) -> Choice:
    """A policy of ``decisions.scout``; its one score is how far a candidate is from the average."""

    def choose(well: Imaged, seen: Overview, k: int, rng: np.random.Generator) -> np.ndarray:
        score = (seen.features**2).sum(axis=1)
        return policy(scout.Candidates(well, seen.xy, score), rng)[:k]

    return choose


CHOICES: dict[str, Choice] = {
    "random": _scored(scout.by_random),
    "even_in_space": lambda well, seen, k, rng: equal_shares(seen.xy, k, rng),
    "farthest_in_space": _scored(scout.by_distance),
    "features_equal_shares": lambda well, seen, k, rng: equal_shares(seen.features, k, rng),
    "features_whole_range": _whole_range,
    "score_strata": _scored(scout.by_strata),
    "striking": _scored(scout.by_score),
    "random_and_striking": _scored(scout.in_turn),
}


def _method(unit: str, name: str, k: int) -> Method:
    def run(data: Scanned, context: dict[str, Any]) -> dict[str, float]:
        cells = []
        for well, scan in zip(data.wells, data.scans, strict=True):
            chosen = CHOICES[name](well, scan[unit], k, context["rng"])
            cells.append(cells_in(well, chosen) if unit == "fields" else chosen)
        n = len(data.wells)
        return judged(data, cells, [k] * n, [True] * n)

    role = "comparator" if name == "random" else "candidate"
    return Method(f"{unit}:{name}:{k}", run, role, primary="mean_error")


SCENARIOS: dict[str, dict[str, Any]] = {
    "seen": {"seen": 0.9},
    "half_seen": {"seen": 0.5},
    "not_seen": {"seen": 0.0},
    "strong_seen": {**STRONG, "seen": 0.9},
    "niche_seen": {**NICHE, "seen": 0.9},
    "niche_not_seen": {**NICHE, "seen": 0.0},
    "artefact_seen": {"seen": 0.9, "artefact": True},
    "artefact_not_seen": {"seen": 0.0, "artefact": True},
    "difference": {**EFFECT, "seen": 0.9},
}
MODULE = Module(
    name="overview_first",
    title="an overview, then the fields or cells",
    simulate=Scanned,
    points=points(SCENARIOS),
    methods=tuple(
        _method(unit, name, k)
        for unit in ("fields", "cells")
        for name in CHOICES
        if (unit, name) != ("cells", "farthest_in_space")  # too slow on 26,000 cells
        for k in (5, 10, 20, 40)
    ),
    rules=(),
)
