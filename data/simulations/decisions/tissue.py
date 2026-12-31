"""A piece of tissue with known truth, and the fields imaged in it: the outcome generator of the
rare-frequency module (P6), and of any later module that needs structure in space.

The sample is a square of ``side`` by ``side`` units; a field of the usual size is 1 by 1. It
holds a random number of cells (``cells`` per unit square on average). Each cell carries a rare
label (``labels``) and a ``feature``, both from maps over the tissue:

- **the rare label**, by ``structure``: ``uniform`` (the same chance everywhere), ``correlated``
  (the chance varies smoothly, ``patchiness`` its SD on the logit scale and ``length`` its
  correlation length in units), ``gradient`` (from none at one edge to twice the average at the
  other) or ``niche`` (one round region of ``niche_share`` of the area holds every labelled
  cell). The chance averages ``prevalence`` over the area in every structure, so what differs is
  only where the labelled cells are;
- **the feature**: normal with SD 1, of which ``feature_share`` of the variance follows a map of
  the same ``length``, plus ``feature_gradient`` SDs from one edge to the other;
- ``crowding`` ties the density of cells to the map of the label, ``(1 + chance / average
  chance) ** crowding`` (above 0: crowded where the label is common).

``acquire`` images ``fields`` squares of ``field_side`` units on a grid without overlap, placed
at ``random``, in ``raster`` (neighbours, row by row, from a random corner) or ``dispersed``
(each as far as possible from those before). The field's size and its place are separate
choices. The maps join opposite edges, so opposite corners resemble each other, unless
``open_edges`` (what a study of where to image needs). ``sensitivity`` and ``specificity`` say how
often the recorded label is right.

``Imaged.counts_at`` gives the counts of any other choice of fields in the same tissue, so policies
that choose positions can be compared on one truth (``scout``).

``truth`` holds what real data never show: the share of labelled cells in the whole tissue
(``prevalence``), the share of the grid's fields that hold one (``occupancy``), and the
feature's mean (``mean``).

The idea of tissue with known structure follows Baker et al. 2023 (Nature Methods 20:424-431);
none of their code is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from math import ceil
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.special import expit

from morphocoverage.retrospective.stage import dispersed_order

from .design import check_range

STRUCTURES = ("uniform", "correlated", "gradient", "niche")
PLACEMENTS = ("random", "raster", "dispersed")
GRID = 128  # the maps' pixels along one side


@dataclass(frozen=True)
class Tissue:
    """The tissue and how it is imaged (see the module)."""

    structure: str = "uniform"
    prevalence: float = 0.01
    patchiness: float = 1.5
    length: float = 3.0
    niche_share: float = 0.05
    side: int = 24
    cells: float = 40.0
    crowding: float = 0.0
    feature_share: float = 0.1
    feature_gradient: float = 0.0
    fields: int = 20
    field_side: float = 1.0
    placement: str = "random"
    sensitivity: float = 1.0
    specificity: float = 1.0
    open_edges: bool = False

    def __post_init__(self) -> None:
        if self.structure not in STRUCTURES or self.placement not in PLACEMENTS:
            raise ValueError(f"structure is one of {STRUCTURES}, placement one of {PLACEMENTS}")
        if not 0 < self.prevalence < 0.5 or not 0 < self.niche_share <= 1:
            raise ValueError("prevalence is above 0 and below 0.5, niche_share above 0, at most 1")
        if self.structure == "niche" and self.prevalence > self.niche_share:
            raise ValueError("a niche cannot hold more labelled cells than cells")
        if not 0 <= self.feature_share <= 1:
            raise ValueError("feature_share is between 0 and 1")
        if not (0 < self.sensitivity <= 1 and 0 < self.specificity <= 1):
            raise ValueError("sensitivity and specificity are above 0 and at most 1")
        check_range(self, ("patchiness", "crowding"))
        check_range(self, ("length", "cells", "field_side"), above=True)
        if self.fields > self.positions**2:
            raise ValueError(f"the tissue holds {self.positions**2} fields, not {self.fields}")

    @property
    def positions(self) -> int:
        """The fields along one side of the grid."""
        return int(self.side // self.field_side)


def tissue_from(params: dict[str, Any]) -> Tissue:
    """A ``Tissue`` from its keys of ``params`` (the others ignored)."""
    names = {f.name for f in fields(Tissue)}
    return Tissue(**{k: v for k, v in params.items() if k in names})


@dataclass(frozen=True)
class Imaged:
    """The cells of the tissue, each with its field of the grid (``at``, -1 outside it), and the
    fields imaged (``chosen``, in acquisition order)."""

    spec: Tissue
    labels: np.ndarray
    recorded: np.ndarray
    feature: np.ndarray
    at: np.ndarray
    chosen: np.ndarray
    chance: np.ndarray

    def _per_field(self, values: np.ndarray) -> np.ndarray:
        inside = self.at >= 0
        return np.bincount(self.at[inside], values[inside], minlength=self.spec.positions**2)

    @cached_property
    def truth(self) -> dict[str, float]:
        """The whole tissue's ``prevalence``, ``occupancy`` and ``mean``."""
        return {
            "prevalence": float(self.labels.mean()),
            "occupancy": float((self._per_field(self.labels) > 0).mean()),
            "mean": float(self.feature.mean()),
        }

    @cached_property
    def chance_per_field(self) -> np.ndarray:
        """The average chance of the label of the cells of every field of the grid (0 without a
        cell)."""
        cells = self._per_field(np.ones(len(self.labels)))
        return self._per_field(self.chance) / np.maximum(cells, 1)

    def counts_at(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per field of ``places``: the cells recorded with the label, and all cells."""
        cells = self._per_field(np.ones(len(self.labels)))
        return self._per_field(self.recorded)[places], cells[places]

    @property
    def counts(self) -> tuple[np.ndarray, np.ndarray]:
        """``counts_at`` of the fields imaged, in order."""
        return self.counts_at(self.chosen)

    def field_values(self) -> list[np.ndarray]:
        """The feature's values of each imaged field, in order."""
        return [self.feature[self.at == f] for f in self.chosen]


def _smooth(spec: Tissue, rng: np.random.Generator) -> np.ndarray:
    """A standard normal map of correlation length ``spec.length`` (Gaussian, no edge effect)."""
    sigma = spec.length / spec.side * GRID / 2
    margin = ceil(4 * sigma) if spec.open_edges else 0  # as far as the filter reaches: cut off
    noise = rng.normal(size=(GRID + 2 * margin, GRID + 2 * margin))
    found = gaussian_filter(noise, sigma, mode="wrap")[margin:, margin:][:GRID, :GRID]
    return (found - found.mean()) / found.std()


def _across() -> np.ndarray:
    """0 at the left edge of the map, 1 at the right."""
    return np.tile((np.arange(GRID) + 0.5) / GRID, (GRID, 1))


def chance_map(spec: Tissue, rng: np.random.Generator) -> np.ndarray:
    """The chance of the label over the tissue; its average is ``prevalence``."""
    if spec.structure == "gradient":
        return 2 * spec.prevalence * _across()
    if spec.structure == "niche":
        rows, columns = np.indices((GRID, GRID)) + 0.5
        row, column = rng.uniform(0.25, 0.75, 2) * GRID
        distance = np.hypot(rows - row, columns - column)
        inside = distance <= np.quantile(distance, spec.niche_share)
        return np.where(inside, spec.prevalence / inside.mean(), 0.0)
    if spec.structure == "correlated":
        waves = spec.patchiness * _smooth(spec, rng)
        level = brentq(lambda a: expit(a + waves).mean() - spec.prevalence, -40, 40)
        return expit(level + waves)
    return np.full((GRID, GRID), spec.prevalence)


def _placed(spec: Tissue, rng: np.random.Generator) -> np.ndarray:
    """The fields imaged, as places on the grid, in acquisition order."""
    n = spec.positions
    if spec.placement == "random":
        return rng.permutation(n * n)[: spec.fields]
    start = int(rng.integers(n * n))
    if spec.placement == "raster":
        return (start + np.arange(spec.fields)) % (n * n)
    xy = np.column_stack(np.unravel_index(np.arange(n * n), (n, n))).astype(float)
    return dispersed_order(xy, start)[: spec.fields]


def acquire(spec: Tissue, rng: np.random.Generator) -> Imaged:
    """One piece of tissue, imaged as ``spec`` says."""
    chance = chance_map(spec, rng)
    density = (1 + chance / chance.mean()) ** spec.crowding
    pixel = rng.poisson(spec.cells * spec.side**2 * density / density.sum())
    row, column = np.repeat(np.indices((GRID, GRID)).reshape(2, -1), pixel.reshape(-1), axis=1)
    n = len(row)
    labels = rng.random(n) < chance[row, column]
    wrong = rng.random(n) >= np.where(labels, spec.sensitivity, spec.specificity)
    waves = _smooth(spec, rng)[row, column]
    share = spec.feature_share
    feature = np.sqrt(share) * waves + np.sqrt(1 - share) * rng.normal(size=n)
    feature += spec.feature_gradient * (_across()[row, column] - 0.5)
    y, x = (((v + rng.random(n)) * spec.side / GRID / spec.field_side).astype(int)
            for v in (row, column))  # fmt: skip
    k = spec.positions
    at = np.where((y < k) & (x < k), y * k + x, -1)
    placed = _placed(spec, rng)
    return Imaged(spec, labels, labels ^ wrong, feature, at, placed, chance[row, column])


__all__ = ["PLACEMENTS", "STRUCTURES", "Imaged", "Tissue", "acquire", "chance_map", "tissue_from"]
