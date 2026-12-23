"""The simulated searches of PLAN.md, one function a question, every dataset on its own seed.

    PYTHONPATH=src:data/simulations python -m settings_search.run_simulations \
        scores --datasets 40 --out /somewhere/outside/the/repository

``scores`` (questions 1 and 2), ``dims`` (3), ``unknown`` and ``repeats`` (4), ``luck`` and
``reference`` (5), ``optuna`` (6),
``units`` (cell or field) and ``mixed`` (both kinds of features). Each writes one long table
that ``summarise.py`` reads.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from morphocoverage.sampling_unit import TrialScoreOptions, max_over_trials_reference
from morphocoverage.separation import _scores

from .scores import every_score, prepared, score, unit_scores
from .simulate import CLEAN, NULL, SCENARIOS, Dataset, Table, of_kind, settings

Rows = list[dict[str, Any]]
SEED = 606
N_SETTINGS = 24
KINDS = ("named", "embedding")


def drawn(seed: int, n: int = N_SETTINGS) -> np.ndarray:
    """The settings of one dataset's search."""
    return settings(n, np.random.default_rng([seed, 9]))


def scores_job(scenario: str, kind: str, dataset: int) -> Rows:
    """Every score of 24 settings on one dataset of a scenario."""
    data = Dataset(of_kind(SCENARIOS[scenario], kind), SEED + dataset)
    rows: Rows = []
    for i, setting in enumerate(drawn(SEED + dataset)):
        truth, table = data.truth(setting), data.features(setting)
        for (name, geometry), value in every_score(table, kind).items():
            rows.append(
                {
                    "scenario": scenario,
                    "kind": kind,
                    "dataset": dataset,
                    "setting": i,
                    "score": name,
                    "geometry": geometry,
                    "mean": value.mean(),
                    "worst": value.min(),
                    "truth": truth.mean(),
                    "truth_worst": truth.min(),
                }
            )
    return rows


def loss_job(kind: str, dataset: int) -> Rows:
    """The same cells and setting with 100, 60 and 20% of the cells, fields or repeats' fields."""
    rows: Rows = []
    for fields, cells in ((6, 40), (6, 24), (6, 8), (3, 40), (12, 40)):
        design = replace(of_kind(CLEAN, kind), fields=fields, cells=cells)
        data = Dataset(design, SEED + dataset)
        for i, setting in enumerate(drawn(SEED + dataset, 4)):
            for (name, geometry), value in every_score(data.features(setting), kind).items():
                rows.append(
                    {
                        "kind": kind,
                        "dataset": dataset,
                        "setting": i,
                        "fields": fields,
                        "cells": cells,
                        "score": name,
                        "geometry": geometry,
                        "mean": value.mean(),
                    }
                )
    return rows


def dims_job(effect: str, dataset: int) -> Rows:
    """One 32-dimension embedding made wider: with zeros (then rotated) or with noise."""
    base = CLEAN if effect == "clean" else NULL
    data = Dataset(replace(base, kind="embedding", dims=32), SEED + dataset)
    rng = np.random.default_rng([SEED, dataset, 4])
    table = data.features(drawn(SEED + dataset, 1)[0])
    noise = np.median(table.values.std(axis=0))
    rows: Rows = []
    for dims, padding in product((32, 128, 512, 1024), ("zeros", "noise")):
        extra = rng.normal(size=(len(table.values), dims - 32)) * noise * (padding == "noise")
        turn = np.linalg.qr(rng.normal(size=(dims, dims)))[0]
        wide = replace(table, values=np.hstack([table.values, extra]) @ turn)
        for (name, geometry), value in every_score(wide, "embedding").items():
            rows.append(
                {
                    "effect": effect,
                    "dataset": dataset,
                    "dims": dims,
                    "padding": padding,
                    "score": name,
                    "geometry": geometry,
                    "mean": value.mean(),
                }
            )
    return rows


def _well_purity(table: Table, z: np.ndarray, kept: np.ndarray) -> float:
    """The neighbour score with the wells as labels, among the wells ``kept``: the lift of the
    share of neighbours from the cell's own well, its own field left out, mean of the repeats."""
    lifts = []
    for r in np.unique(table.repeat):
        rows = np.flatnonzero((table.repeat == r) & kept)
        found = _scores(z[rows], table.well[rows], table.field[rows], 10, share_ties=False)
        shares, chance, _ = found
        lifts.append((shares.mean() - chance.mean()) / (1 - chance.mean()))
    return float(np.mean(lifts))


def unknown_job(scenario: str, kind: str, dataset: int) -> Rows:
    """The label-free scores, beside ``neighbour`` which knows the conditions; two wells each."""
    design = replace(of_kind(SCENARIOS[scenario], kind), wells=2, fields=4, cells=30)
    data = Dataset(design, SEED + dataset)
    rows: Rows = []
    for i, setting in enumerate(drawn(SEED + dataset)):
        table = data.features(setting)
        z = prepared(table, "column" if kind == "named" else "raw")
        everything = np.ones(len(z), dtype=bool)
        wells, control = (_well_purity(table, z, k) for k in (everything, table.condition == 0))
        values = {
            "wells": wells,
            "wells minus control wells": wells - control,
            "smallest among control wells": -control,
            "conditions known": score(table, "neighbour", "raw", z).mean(),
        }
        truth = data.truth(setting).mean()
        meta = {"scenario": scenario, "kind": kind, "dataset": dataset, "setting": i}
        rows += [{**meta, "score": k, "mean": v, "truth": truth} for k, v in values.items()]
    return rows


def repeats_job(repeats: int, kind: str, dataset: int) -> Rows:
    """Every score with 1, 2 or 3 repeats, brightness differing between the wells."""
    design = replace(of_kind(SCENARIOS["brightness"], kind), repeats=repeats)
    data = Dataset(design, SEED + dataset)
    rows: Rows = []
    for i, setting in enumerate(drawn(SEED + dataset)):
        table, truth = data.features(setting), data.truth(setting).mean()
        for (name, geometry), value in every_score(table, kind).items():
            rows.append(
                {
                    "repeats": repeats,
                    "kind": kind,
                    "dataset": dataset,
                    "setting": i,
                    "score": name,
                    "geometry": geometry,
                    "mean": value.mean(),
                    "truth": truth,
                }
            )
    return rows


LUCK_SCORES = ("neighbour", "classifier")


def units_job(scenario: str, kind: str, dataset: int) -> Rows:
    """Per cell, per cell without its field, or per field (``scores.unit_scores``)."""
    data = Dataset(of_kind(SCENARIOS[scenario], kind), SEED + dataset)
    rows: Rows = []
    for i, setting in enumerate(drawn(SEED + dataset)):
        truth = data.truth(setting).mean()
        for (unit, name, geometry), value in unit_scores(data.features(setting), kind).items():
            meta = {"scenario": scenario, "kind": kind, "dataset": dataset, "setting": i}
            what = {"unit": unit, "score": name, "geometry": geometry}
            rows.append({**meta, **what, "mean": value.mean(), "truth": truth})
    return rows


def mixed_job(scenario: str, dataset: int) -> Rows:
    """Named features and an embedding of the same cells, each with its own setting: scored
    together (``columns``: every column standardised; ``blocks``: each table then divided by its
    first singular value, as the package's combined space), or apart and averaged."""
    named, deep = (Dataset(of_kind(SCENARIOS[scenario], kind), SEED + dataset) for kind in KINDS)
    rows: Rows = []
    pairs = zip(drawn(SEED + dataset), drawn(SEED + dataset + 5000), strict=True)
    for i, (first, second) in enumerate(pairs):
        table, wide = named.features(first), deep.features(second)
        a, b, raw = prepared(table, "column"), prepared(wide, "column"), prepared(wide, "raw")
        centred = (x - x.mean(axis=0) for x in (a, raw))
        blocks = np.hstack([x / np.linalg.svd(x, compute_uv=False)[0] for x in centred])
        truth = named.truth(first, (deep, second)).mean()
        for name in ("neighbour", "classifier"):
            alone = [score(table, name, "raw", z).mean() for z in (a, raw)]
            values = {
                "columns": score(table, name, "raw", np.hstack([a, b])).mean(),
                "blocks": score(table, name, "raw", blocks).mean(),
                "apart, averaged": float(np.mean(alone)),
                "named only": alone[0],
                "embedding only": alone[1],
            }
            meta = {"scenario": scenario, "dataset": dataset, "setting": i, "score": name}
            rows += [{**meta, "way": k, "mean": v, "truth": truth} for k, v in values.items()]
    return rows


def luck_job(fields: int, conditions: int, repeats: int, dataset: int) -> Rows:
    """100 settings (the first is the default) scored on the search's fields, then on new fields
    of the same repeats and, a new experiment with the same effects, on three new repeats."""
    effects = tuple(np.linspace(0.4, 1.6, conditions))
    design = replace(CLEAN, effects=effects, repeats=repeats, fields=fields, cells=20)
    data = Dataset(design, SEED + dataset)
    new_fields = Dataset(replace(design, fields=6, new_wells=1), SEED + dataset)
    other = replace(design, fields=6, repeats=3, new_wells=2, new_repeats=1)
    new_repeats = Dataset(other, SEED + dataset)
    rows: Rows = []
    for i, setting in enumerate(drawn(SEED + dataset, 100)):
        search = data.features(setting)
        later = {"new fields": new_fields.features(setting)}
        later["new repeats"] = new_repeats.features(setting)
        for name in LUCK_SCORES:
            rows.append(
                {
                    "fields": fields,
                    "conditions": conditions,
                    "repeats": repeats,
                    "dataset": dataset,
                    "setting": i,
                    "score": name,
                    "truth": data.truth(setting).mean(),
                    "search": score(search, name).mean(),
                    **{k: score(t, name).mean() for k, t in later.items()},
                }
            )
    return rows


def reference_job(scenario: str, wells: int, dataset: int) -> Rows:
    """``max_over_trials_reference`` on 10 settings: is the best trial above shuffled ones?"""
    design = replace(SCENARIOS[scenario], wells=wells, fields=6 // wells, cells=15)
    # One condition against the control: each shuffle scores every trial again.
    design = replace(design, brightness_wells=0.8, effects=design.effects[-1:])
    data = Dataset(design, SEED + dataset)
    trials, fovs = {}, None
    columns = [f"f{i}" for i in range(design.dims)]
    for i, setting in enumerate(drawn(SEED + dataset, 10)):
        table = data.features(setting)
        trials[i] = pd.DataFrame(table.values, columns=columns).assign(
            condition=np.char.add("c", table.condition.astype(str)).astype(object),
            biological_repeat=np.char.add("r", table.repeat.astype(str)).astype(object),
            repeat_group=np.char.add("r", table.repeat.astype(str)).astype(object),
            well=np.char.add("w", table.well.astype(str)).astype(object),
            position_id=np.char.add("p", table.field.astype(str)).astype(object),
        )
        fovs = trials[i].drop(columns=columns).drop_duplicates()
    rows: Rows = []
    for unit in ("well", None) if wells > 1 else (None,):
        found = max_over_trials_reference(
            {k: t.drop(columns="well") for k, t in trials.items()},
            fovs if unit else fovs.drop(columns="well"),
            features=columns,
            control="c0",
            n_shuffles=39,
            unit_col=unit,
            options=TrialScoreOptions(aggregate="mean", random_state=dataset),
        )
        rows.append(
            {
                "scenario": scenario,
                "wells": wells,
                "shuffled": unit or "field",
                "dataset": dataset,
                "p": found.p,
                "status": found.status,
            }
        )
    return rows


def _jobs(question: str, datasets: int) -> Iterator[tuple[Callable[..., Rows], tuple[Any, ...]]]:
    from .run_optuna import optuna_job

    grids: dict[str, tuple[Callable[..., Rows], tuple[Any, ...]]] = {
        "scores": (scores_job, (SCENARIOS, KINDS)),
        "loss": (loss_job, (KINDS,)),
        "dims": (dims_job, (("clean", "null"),)),
        "unknown": (unknown_job, (("clean", "brightness", "density", "null"), KINDS)),
        "repeats": (repeats_job, ((1, 2, 3), KINDS)),
        "units": (units_job, (SCENARIOS, KINDS)),
        "mixed": (mixed_job, (("clean", "brightness", "hard one"),)),
        "luck": (luck_job, ((3, 6, 12, 24), (2, 5, 10), (1, 3))),
        "reference": (reference_job, (("null", "batch", "clean"), (1, 2))),
        "optuna": (optuna_job, (("clean", "hard one"),)),
    }
    job, grid = grids[question]
    for dataset in range(datasets):
        for point in product(*grid):
            # Luck varies the fields at 5 conditions, and the conditions at 6 fields.
            if question != "luck" or point[0] == 6 or point[1] == 5:
                yield job, (*point, dataset)


def _run(job: tuple[Callable[..., Rows], tuple[Any, ...]]) -> Rows:
    return job[0](*job[1])


def main() -> None:
    """Run one question's grid on every processor and write ``<question>.parquet``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--datasets", type=int, default=3)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    jobs = list(_jobs(args.question, args.datasets))
    rows: Rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, found in enumerate(pool.map(_run, jobs)):
            rows += found
            if i % 20 == 0:
                print(f"{i + 1}/{len(jobs)} {time.perf_counter() - start:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(args.out / f"{args.question}.parquet")
    print(f"{args.question}: {len(jobs)} jobs in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
