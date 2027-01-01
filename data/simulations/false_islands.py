"""Does umap-learn's new layout draw islands that are not there?

Made-up cells of one cloud (``KINDS``), some with one clear group besides (6% of the cells, 20 SD
away on two features), are mapped as the report maps them, in umap-learn's old layout
(``compatibility_layout=True``, the report's) and in its new one. An island is a piece of the cloud,
of 15 cells or more, that stands apart on the map: no cell of it lies within ``APART`` times the
typical distance of a cell to its 5th neighbour from the rest. The clear group is left out: it is
real.

These kinds are not every kind: with three features, or very skewed ones, the old layout can draw
false islands too, less often than the new one (an independent review, 1 January 2027).

One row per kind, number of cells and layout in ``results/false_islands.csv``, over ``N_REPLICATES``
data sets: how often a map has a false island, how many it has, and their share of the cells.

About ten minutes on four processors, from the repository root::

    PYTHONPATH=src python data/simulations/false_islands.py [workers]
"""

from __future__ import annotations

import sys
import warnings
import zlib
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from morphocoverage.embedding import MIN_DIST, N_NEIGHBORS, _standardised

N_REPLICATES = 10
CELLS = (1000, 3600, 10_000)
APART, SMALLEST = 4, 15
KINDS = (
    "4 features",
    "4 features, a clear group",
    "4 features, skewed",
    "9 features",
    "9 features, a clear group",
    "9 features, skewed",
    "30 features",
)
RESULTS = Path(__file__).resolve().parent / "results"


def cells(kind: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The features of ``n`` cells, and which are of the clear group."""
    values, group = rng.normal(size=(n, int(kind.split()[0]))), np.zeros(n, dtype=bool)
    if kind.endswith("skewed"):
        values = np.exp(0.6 * values)
    if kind.endswith("group"):
        group[: round(0.06 * n)] = True
        values[group, :2] += 20
    return values, group


def islands(points: np.ndarray) -> tuple[int, float]:
    """How many pieces of one cloud stand apart on the map, and their share of it."""
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    near = NearestNeighbors(n_neighbors=6).fit(points).kneighbors(points)[0][:, 5]
    piece = DBSCAN(eps=APART * np.median(near), min_samples=3).fit_predict(points)
    sizes = np.sort(np.bincount(piece[piece >= 0]))[::-1]
    apart = sizes[1:][sizes[1:] >= SMALLEST]
    return len(apart), float(apart.sum() / len(points))


def replicate(task: tuple[str, int, int]) -> list[dict]:
    """One data set mapped in both layouts."""
    import umap

    warnings.filterwarnings("ignore")  # fallback: umap-learn's note on its seed, one per call
    kind, n, seed = task
    values, group = cells(kind, n, np.random.default_rng([zlib.crc32(kind.encode()), n, seed]))
    z, _ = _standardised(values)
    rows = []
    for layout, compatible in (("old", True), ("new", False)):
        made = umap.UMAP(
            n_neighbors=N_NEIGHBORS,
            min_dist=MIN_DIST,
            random_state=seed,
            n_jobs=1,
            compatibility_layout=compatible,
        )
        count, share = islands(made.fit_transform(z)[~group])
        rows.append(
            {"kind": kind, "cells": n, "layout": layout}
            | {"any": count > 0, "islands": count, "share": share}
        )
    return rows


def main() -> None:
    """Every setting, and its table."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with Pool(workers) as pool:
        tasks = list(product(KINDS, CELLS, range(N_REPLICATES)))
        runs = [row for rows in pool.map(replicate, tasks, chunksize=1) for row in rows]
    by = ["kind", "cells", "layout"]
    table = pd.DataFrame(runs).groupby(by, sort=False).mean().round(3).reset_index()
    table.to_csv(RESULTS / "false_islands.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
