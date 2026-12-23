"""Question 6: which Optuna choices matter, on simulated searches (PLAN.md, section 3).

Optuna is imported here only: it is a tool of the study, never a dependency of the package.
Every sampler searches the same dataset with the same score (``neighbour``, column), so a
difference is the sampler's. A trial's cost is counted in extracted fields.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna

from .scores import prepared, score
from .simulate import PARAMETERS, SCENARIOS, Dataset, Table

optuna.logging.set_verbosity(optuna.logging.ERROR)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
BUDGETS = (20, 50, 100)
SEED = 606


def _samplers(seed: int) -> dict[str, Any]:
    pick = optuna.samplers
    return {
        "random": pick.RandomSampler(seed=seed),
        "TPE": pick.TPESampler(seed=seed, multivariate=False),
        "TPE multivariate": pick.TPESampler(seed=seed, multivariate=True),
        "CMA-ES": pick.CmaEsSampler(seed=seed),
    }


def _asked(trial: optuna.Trial) -> np.ndarray:
    return np.array([trial.suggest_float(name, 0, 1) for name in PARAMETERS])


def _neighbour(table: Table) -> np.ndarray:
    return score(table, "neighbour", "column", prepared(table, "column"))


def optuna_job(scenario: str, dataset: int) -> list[dict[str, Any]]:
    """Every sampler, stopping rule and pair of objectives on one dataset."""
    data = Dataset(SCENARIOS[scenario], SEED + dataset)
    fields = data.design.fields
    # The best truth any setting reaches and a random pick's, for the regret.
    pool = [data.truth(s).mean() for s in np.random.default_rng(1).random((4000, len(PARAMETERS)))]
    best, chance = max(pool), float(np.mean(pool))
    first = np.unique(data.field, return_index=True)[1]
    # A field's place within its condition and repeat: the order they are revealed in.
    rows: list[dict[str, Any]] = []

    def note(search: str, trials: int, cost: float, setting: np.ndarray) -> None:
        lost = (best - data.truth(setting).mean()) / (best - chance)
        rows.append(
            {
                "scenario": scenario,
                "dataset": dataset,
                "search": search,
                "budget": trials,
                "fields": cost,
                "regret": lost,
            }
        )

    def one(trial: optuna.Trial) -> float:
        return float(_neighbour(data.features(_asked(trial))).mean())

    def settings_of(trial: Any) -> np.ndarray:
        return np.array([trial.params[p] for p in PARAMETERS])

    for name, sampler in _samplers(dataset).items():
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(one, n_trials=max(BUDGETS))
        for budget in BUDGETS:
            kept = max(study.trials[:budget], key=lambda t: t.value)
            note(name, budget, budget, settings_of(kept))

    def two(trial: optuna.Trial) -> tuple[float, float]:
        found = _neighbour(data.features(_asked(trial)))
        return float(found.mean()), float(found.min())

    several = {
        "two scores, NSGA-II": optuna.samplers.NSGAIISampler(seed=dataset, population_size=20),
        "two scores, TPE": optuna.samplers.TPESampler(seed=dataset, multivariate=False),
    }
    for name, sampler in several.items():
        study = optuna.create_study(directions=["maximize"] * 2, sampler=sampler)
        study.optimize(two, n_trials=max(BUDGETS))
        for budget in BUDGETS:
            values = np.array([t.values for t in study.trials[:budget]])
            # Among the trials, the best average rank over the two scores.
            ranks = values.argsort(axis=0).argsort(axis=0).sum(axis=1)
            note(name, budget, budget, settings_of(study.trials[int(np.argmax(ranks))]))

    place = data.field[first] % fields
    order = place[data.field]
    steps = (2, 4, fields)

    def staged(trial: optuna.Trial) -> float:
        table = data.features(_asked(trial))
        value = np.nan
        for step in steps:
            value = float(_neighbour(table.rows(order < step)).mean())
            trial.set_user_attr("fields", step)
            trial.report(value, step)
            if step < fields and trial.should_prune():
                raise optuna.TrialPruned
        return value

    pruners = {
        "median": optuna.pruners.MedianPruner(n_startup_trials=5),
        "halving": optuna.pruners.SuccessiveHalvingPruner(min_resource=2, reduction_factor=2),
    }
    for pruner_name, pruner in pruners.items():
        for sampler_name in ("random", "TPE"):
            sampler = _samplers(dataset)[sampler_name]
            study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
            # As many trials as the same extracted fields allow.
            cost, limit = 0.0, dict.fromkeys(BUDGETS, True)
            while cost < max(BUDGETS):
                study.optimize(staged, n_trials=1)
                cost += study.trials[-1].user_attrs["fields"] / fields
                for budget in BUDGETS:
                    if limit[budget] and cost >= budget:
                        limit[budget] = False
                        name = f"{sampler_name}, stopped early ({pruner_name})"
                        note(name, budget, cost, settings_of(study.best_trial))
    return rows
