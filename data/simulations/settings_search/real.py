"""The searches on the Cell Painting tables of ``fetch.py`` (PLAN.md, section 2, real data).

    PYTHONPATH=src:data/simulations python -m settings_search.real \
        --tables /where/fetch/wrote --out /somewhere/outside/the/repository

For each random split (3 repeats and 6 fields a well for the search) every setting is scored by
every score; its reference value is read on the other five repeats, once per repeat (``neighbour``
and ``map``, everything fitted within that repeat) and per pair of repeats (``classifier``,
trained on one and tested on the other).
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from .scores import GEOMETRIES, every_score, prepared, score, unit_scores
from .simulate import Table

SEED = 606
CHANNELS = ("AGP", "DNA", "ER", "Mito", "RNA")
FAMILIES = ("AreaShape", "Intensity", "Texture", "Granularity", "RadialDistribution")
FAMILIES += ("Correlation", "Neighbors")
SCALES = (3, 5, 10)
N_NAMED, N_SPLITS, SEARCH_REPEATS, SEARCH_FIELDS = 150, 12, 3, 6
CELLS = 20  # a field, of the 40 fetched (REPORT.md, deviations)
UNITS = 4  # one EfficientNet number in four (REPORT.md, deviations)
Setting = dict[str, Any]


class Tables:
    """The three fetched tables, opened once per process and read by setting."""

    def __init__(self, folder: Path) -> None:
        self.meta, self.values, self.names = {}, {}, {}
        for kind in ("named", "efficientnet", "cpcnn"):
            meta = pd.read_csv(folder / f"{kind}.csv")
            place = meta.groupby(["plate", "well", "site"]).cumcount().to_numpy()
            self.meta[kind] = meta.assign(kept=place < CELLS)
            self.values[kind] = np.load(folder / f"{kind}.npy", mmap_mode="r")
            self.names[kind] = (folder / f"{kind}.txt").read_text().split()
        # A column with a missing or infinite value anywhere is no setting's.
        self.finite = np.isfinite(self.values["named"]).all(axis=0)

    def columns(self, setting: Setting) -> np.ndarray:
        """The columns a named setting reads."""
        kept = []
        for i, name in enumerate(self.names["named"]):
            part = name.split("_")
            channels = [c for c in CHANNELS if c in part]
            fine = self.finite[i] and part[0] in setting["compartments"]
            fine = fine and part[1] in setting["families"]
            fine = fine and all(c in setting["channels"] for c in channels)
            if fine and part[1] == "Texture":
                fine = str(setting["scale"]) in part or f"{setting['scale']:02d}" in part
            if fine:
                kept.append(i)
        return np.array(kept, dtype=int)

    def read(self, setting: Setting, conditions: str) -> tuple[Table, np.ndarray]:
        """The cells of one setting and each one's field number (1 to 9) in its well.
        ``conditions``: ``compounds`` or ``false`` (the other DMSO wells), code 0 the control."""
        source = setting["source"]
        meta = self.meta[source]
        false = meta["condition"].str.startswith("false")
        kept = meta["kept"] & (false if conditions == "false" else ~false)
        kept |= meta["kept"] & (meta["condition"] == "DMSO")
        if setting.get("edge") == "dropped":
            kept &= ~meta["region_outside_image"].astype(bool)
        rows = np.flatnonzero(kept)
        if source == "named":
            columns = self.columns(setting)
        elif source == "cpcnn":
            columns = np.arange(len(self.names[source]))
        else:
            channel = [n.split("_")[0] for n in self.names[source]]
            columns = np.flatnonzero(np.isin(channel, [c.lower() for c in setting["channels"]]))
            columns = columns[::UNITS]
        values = np.asarray(self.values[source][rows][:, columns], float)
        values = values[:, values.std(axis=0) > 0]
        meta = meta.iloc[rows]
        names = ["DMSO", *sorted(set(meta["condition"]) - {"DMSO"})]
        condition = meta["condition"].map({n: i for i, n in enumerate(names)}).to_numpy()
        repeat = np.unique(meta["plate"], return_inverse=True)[1]
        field = meta.groupby(["plate", "well", "site"]).ngroup().to_numpy()
        well = meta.groupby(["plate", "well"]).ngroup().to_numpy()
        return Table(values, condition, repeat, field, well), meta["site"].to_numpy()


def every_setting(tables: Tables) -> list[Setting]:
    """150 named settings drawn at random, then every embedding setting."""
    rng = np.random.default_rng(SEED)
    found: list[Setting] = []

    def some(options: tuple[str, ...], share: float) -> list[str]:
        while True:
            kept = [o for o in options if rng.random() < share]
            if kept:
                return kept

    while len(found) < N_NAMED:
        setting = {
            "source": "named",
            "compartments": [["Cells"], ["Nuclei"], ["Cells", "Nuclei"]][rng.integers(3)],
            "families": some(FAMILIES, 0.5),
            "channels": some(CHANNELS, 0.6),
            "scale": int(rng.choice(SCALES)),
        }
        if len(tables.columns(setting)) >= 5 and setting not in found:
            found.append(setting)
    for edge in ("kept", "dropped"):
        for size in range(1, 6):
            for channels in combinations(CHANNELS, size):
                found.append({"source": "efficientnet", "channels": list(channels), "edge": edge})
    # The CPCNN files mark every cell as reaching outside the image, so none can be dropped.
    found.append({"source": "cpcnn", "channels": ["all"], "edge": "kept"})
    return found


def splits() -> list[np.ndarray]:
    """The repeats each random search reads."""
    rng = np.random.default_rng(SEED)
    return [np.sort(rng.permutation(8)[:SEARCH_REPEATS]) for _ in range(N_SPLITS)]


def search_fields() -> np.ndarray:
    """The six fields of a well the searches read; the other three are the new fields."""
    return np.sort(np.random.default_rng(SEED + 1).permutation(np.arange(1, 10))[:SEARCH_FIELDS])


_TABLES: Tables | None = None


def _open(folder: Path) -> None:
    global _TABLES
    _TABLES = Tables(folder)


def one_setting(job: tuple[int, Setting, str]) -> list[dict[str, Any]]:
    """One setting: its scores in every split, on the search's fields and on the new fields, and
    its reference readings per repeat and pair of repeats."""
    number, setting, conditions = job
    assert _TABLES is not None
    table, site = _TABLES.read(setting, conditions)
    kind = "named" if setting["source"] == "named" else "embedding"
    seen = np.isin(site, search_fields())
    rows: list[dict[str, Any]] = []
    meta = {
        "setting": number,
        "kind": kind,
        "conditions": conditions,
        "features": table.values.shape[1],
    }

    def note(what: str, where: str, found: dict[tuple[str, str], np.ndarray]) -> None:
        for (name, geometry), value in found.items():
            rows.append(
                {
                    **meta,
                    "read": what,
                    "where": where,
                    "score": name,
                    "geometry": geometry,
                    "mean": value.mean(),
                    "worst": value.min(),
                }
            )

    n_splits = N_SPLITS if conditions == "compounds" else 3
    for i, repeats in enumerate(splits()[:n_splits]):
        inside = np.isin(table.repeat, repeats)
        here = table.rows(inside & seen)
        scored = every_score(here, kind)
        note("search", str(i), scored)
        units = unit_scores(here, kind, scored)
        for unit in dict.fromkeys(key[0] for key in units):
            note(unit, str(i), {key[1:]: v for key, v in units.items() if key[0] == unit})
    if conditions == "false":
        return rows
    geometries = GEOMETRIES if kind == "embedding" else GEOMETRIES[:1]
    for r in range(8):
        here = table.rows(table.repeat == r)
        for geometry in geometries:
            z = prepared(here, geometry)
            readings = {(n, geometry): score(here, n, geometry, z) for n in ("neighbour", "map")}
            note("reference", str(r), readings)
    # Trained on one repeat, tested on the other: the two repeats as two folds.
    for a, b in combinations(range(8), 2):
        pair = table.rows(np.isin(table.repeat, (a, b)))
        geometry = "white" if kind == "embedding" else "column"
        note(
            "reference", f"{a}-{b}", {("classifier", geometry): score(pair, "classifier", geometry)}
        )
    return rows


def _jobs(tables: Tables, only: int | None) -> Iterator[tuple[int, Setting, str]]:
    found = list(enumerate(every_setting(tables)))
    if only:
        found = found[:: len(found) // only]
    for conditions in ("compounds", "false"):
        for number, setting in found:
            yield number, setting, conditions


def main() -> None:
    """Score every setting (or ``--only`` a few) and write ``real.parquet`` and the settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", type=int)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    tables = Tables(args.tables)
    jobs = list(_jobs(tables, args.only))
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(args.workers, initializer=_open, initargs=(args.tables,)) as pool:
        for i, found in enumerate(pool.map(one_setting, jobs)):
            rows += found
            if i % 10 == 0:
                print(f"{i + 1}/{len(jobs)} {time.perf_counter() - start:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(args.out / "real.parquet")
    listed = pd.DataFrame(every_setting(tables))
    listed.to_json(args.out / "real_settings.json", orient="records", lines=True)
    print(f"real: {len(jobs)} jobs in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
