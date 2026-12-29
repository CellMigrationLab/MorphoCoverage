"""How many groups does "Are there distinct groups of cells?" list when there are none, and what
does its answer say then?

``sampling_unit.find_populations`` lists every cluster (exploratory). HDBSCAN, which must cut its
points into two clusters or none, cuts data without any group into many. Two values say how far to
trust the list: a group's ``purity`` (from ``CLEAR`` it stands clearly apart) and the search's
``one_cloud`` (the cells may be one cloud: no group reaches the limit, and HDBSCAN allowed to answer
one cluster finds none). The report answers "No group stands clearly apart" when the cells may be
one cloud and no group's share differs between the two conditions over the three repeats.

Made-up cells, without any group (``FREE``: normal, skewed, heavy-tailed, even, counts, a line, a
bent curve, and many features that repeat one or two measures) and with one or more planted
(``PLANTED``: a share of the cells moved by some SD on four features, a group apart in ten features
that measure two things, or five states). One row per setting in ``results/group_free.csv``, over
``N_REPLICATES`` data sets: the groups listed, how often the cells may be one cloud
(``one_cloud``), how often the report answers so (``none_apart``; no condition has an effect here,
so a share that differs is chance), how often the planted group was listed (a Jaccard index of at
least ``SAME`` with it), and how often a group would stand clearly apart at each of ``LIMITS``
(``clear_96``: the report's; the planted group where there is one, else any group, which is false).

About fifteen minutes on four processors, from the repository root::

    PYTHONPATH=src python data/simulations/group_free.py [workers]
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

from morphocoverage.sampling_unit import find_populations
from morphocoverage.workflows._population_tests import enrichment_tests
from morphocoverage.workflows._populations import PopulationsResult, none_apart

N_REPLICATES = 10
CELLS = 2500
FIELDS = 60
SAME = 0.5
LIMITS = (91, 94, 96, 98)
FREE = (
    "normal, 2 features",
    "normal, 3 features",
    "normal, 4 features",
    "normal, 5 features",
    "normal, 12 features",
    "normal, 30 features",
    "even, 3 features",
    "even, 4 features",
    "even, 5 features",
    "skewed, 12 features",
    "heavy tails, 12 features",
    "counts, 5 features",
    "line, 3 features",
    "curve, 12 features",
    "two measures in 10 features",
    "skewed measures in 10 features",
    "one size in 12 features",
)
# The share of the cells planted and how far, in SD, on each of four features of 12 (or, "in two
# measures", on one of the two measures that ten features repeat).
PLANTED = {
    "1% moved by 3 SD": (0.01, 3.0),
    "1% moved by 2 SD": (0.01, 2.0),
    "3% moved by 1.6 SD": (0.03, 1.6),
    "5% moved by 2 SD": (0.05, 2.0),
    "5% moved by 2.5 SD": (0.05, 2.5),
    "20% moved by 2 SD": (0.20, 2.0),
    "5% moved by 5 SD in two measures": (0.05, 5.0),
    "five states": None,
}
RESULTS = Path(__file__).resolve().parent / "results"


def _repeated(measures: np.ndarray, features: int, rng: np.random.Generator) -> np.ndarray:
    """``features`` features that are mixtures of a few ``measures``, with little noise."""
    mixed = measures @ rng.normal(size=(measures.shape[1], features))
    return mixed + rng.normal(0, 0.1, (len(measures), features))


def _free(scenario: str, rng: np.random.Generator) -> np.ndarray:
    """Cells without any group."""
    shape, _, said = scenario.partition(", ")
    p = int(said.split()[0]) if said else 10
    if shape == "even":
        return rng.uniform(size=(CELLS, p))
    if shape == "counts":
        return rng.poisson(np.exp(rng.normal(0.7, 0.4, (CELLS, 1))), (CELLS, p)).astype(float)
    if shape == "line":
        return rng.normal(size=(CELLS, 1)) * [1, 2, -1] + rng.normal(0, 0.3, (CELLS, p))
    if shape == "curve":
        t, values = rng.uniform(size=CELLS), rng.normal(0, 0.3, (CELLS, p))
        values[:, :3] += np.column_stack([6 * np.cos(4 * t), 6 * np.sin(4 * t), 5 * t])
        return values
    if shape == "two measures in 10 features":
        return _repeated(rng.normal(size=(CELLS, 2)), p, rng)
    if shape == "skewed measures in 10 features":
        return np.exp(0.25 * _repeated(rng.normal(size=(CELLS, 2)), p, rng))
    if shape == "one size in 12 features":
        return rng.normal(0, 2, (CELLS, 1)) + rng.normal(0, 0.5, (CELLS, 12))
    values = rng.normal(size=(CELLS, p))
    if shape == "skewed":
        return np.exp(0.6 * values)
    if shape == "heavy tails":
        return values / np.sqrt(rng.chisquare(4, (CELLS, 1)) / 4)
    return values


def cells(scenario: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The features of the cells, and which are the planted group (state 1 of five states)."""
    if scenario in FREE:
        return _free(scenario, rng), np.zeros(CELLS, dtype=bool)
    values, planted = rng.normal(size=(CELLS, 12)), np.zeros(CELLS, dtype=bool)
    if PLANTED[scenario] is None:
        state = np.arange(CELLS) % 5
        return values + rng.normal(size=(5, 12))[state] * 1.3, state == 1
    share, moved = PLANTED[scenario]
    planted[: int(share * CELLS)] = True
    if scenario.endswith("in two measures"):
        measures = values[:, :2]
        measures[planted, 0] += moved
        return _repeated(measures, 10, rng), planted
    values[planted, :4] += moved
    return values, planted


def replicate(task: tuple[str, int]) -> dict:
    """One data set searched for groups."""
    warnings.filterwarnings("ignore")  # fallback: umap-learn's note on its seed, one per call
    scenario, seed = task
    rng = np.random.default_rng([zlib.crc32(scenario.encode()), seed])
    values, planted = cells(scenario, rng)
    features = [f"f{i}" for i in range(values.shape[1])]
    objects = pd.DataFrame(values, columns=features)
    field = rng.permutation(CELLS) % FIELDS
    objects["condition"] = np.where(field // 3 % 2, "a", "b")
    objects["biological_repeat"] = [f"r{f % 3}" for f in field]
    objects["image_file"] = [f"{f}.tif" for f in field]
    fovs = objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    found = find_populations(
        objects, fovs, features=features, observation_unit="cell", random_state=seed
    )
    table = found.table[found.table["kind"].eq("group")]
    names = list(table["population"])
    marked = objects.assign(**{name: found.membership(name) for name in names})
    tests = enrichment_tests(marked, names, "a")
    held = [found.labels.eq(name).to_numpy() for name in names]
    same = [(h & planted).sum() / (h | planted).sum() >= SAME for h in held]
    purity = table["purity"].to_numpy(float)
    purity = purity[np.array(same, dtype=bool)] if planted.any() else purity
    return {
        "scenario": scenario,
        "groups": len(table),
        "one_cloud": bool(found.settings["one_cloud"]),
        "none_apart": none_apart(PopulationsResult(found, tests, None, "a")),
        "planted_listed": float(any(same)) if planted.any() else np.nan,
        **{f"clear_{x}": bool((purity >= x / 100).any()) for x in LIMITS},
    }


def main() -> None:
    """Every setting, and its table."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    scenarios = [*FREE, *PLANTED]
    with Pool(workers) as pool:
        runs = pool.map(replicate, list(product(scenarios, range(N_REPLICATES))), chunksize=1)
    table = pd.DataFrame(runs).groupby("scenario", sort=False).mean().round(3).reset_index()
    table.to_csv(RESULTS / "group_free.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
