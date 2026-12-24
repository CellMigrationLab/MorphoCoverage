"""What the place of the fields does to "enough", to a rare share and to finding a rare phenotype:
the benchmark's three tissue modules (``decisions/p4_tissue.py``, ``decisions/p6_rare_frequency.py``
and ``decisions/scout.py``) at the development seed.

Written to ``results/tissue_stopping.csv``, ``results/rare_frequency.csv`` and
``results/scout_policies.csv``, one row per setting and method: the average of every output over
``REPLICATES`` pieces of tissue. Development numbers: they show where a method fails, and choose
nothing (docs/common/validation.md). About fifteen minutes on four processors, from the repository
root (add names to run only those)::

    PYTHONPATH=src:data/simulations python data/simulations/tissue.py scout_policies
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
from decisions import p4_tissue, p6_rare_frequency, scout
from decisions.runner import DEVELOPMENT_SEED, RESERVED, Module, run_replicate

REPLICATES = 1000
RESULTS = Path(__file__).resolve().parent / "results"
FILES = {
    "tissue_stopping": p4_tissue,
    "rare_frequency": p6_rare_frequency,
    "scout_policies": scout,
}


def _one(name: str, task: tuple[int, int]) -> list[dict]:
    module: Module = FILES[name].MODULE
    point, replicate = task
    return run_replicate(module, module.points[point], replicate, DEVELOPMENT_SEED, smoke=False)


def summary(name: str, workers: int | None = None) -> pd.DataFrame:
    """The averages of one module, a row per setting and method."""
    points = FILES[name].MODULE.points
    tasks = [(p, i) for p in range(len(points)) for i in range(REPLICATES)]
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        rows = pd.DataFrame(
            row for rows in pool.map(partial(_one, name), tasks, chunksize=20) for row in rows
        )
    if rows["failed"].any():
        raise RuntimeError(f"failed: {rows.loc[rows['failed'] == 1, 'error'].unique()}")
    outputs = [c for c in rows.columns if c not in RESERVED]
    keys = ["point", "question", "method"]
    found = rows.groupby(keys, sort=False)[outputs].mean().round(4).reset_index()
    return found.assign(replicates=REPLICATES)


def main(names: Sequence[str]) -> None:
    """Run the modules named (all by default) and write their tables."""
    for name in names or FILES:
        summary(name).to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"wrote {name}.csv", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
