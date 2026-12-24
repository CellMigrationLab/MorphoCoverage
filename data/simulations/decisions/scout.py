"""Looking first at low magnification, then choosing the fields: does it find a rare phenotype
sooner, and what does it cost? (#206, #194, #262).

Aim: a simulation of position selection; it selects nothing and says nothing about a real
microscope. Every place of the tissue's grid (``tissue``) is a candidate field with one ``score``
from the overview. The score follows the field's true chance of the labelled cells with
correlation ``predictive`` (0: the overview does not show the phenotype); with ``artefact``, the
places of one patch elsewhere get high scores for nothing. A policy sees the scores and the
places, never a cell, and gives the order in which up to ``BUDGET`` fields are imaged:

- ``random``, and ``dispersed`` (each place as far as possible from those before);
- ``representative``: a random place of every stratum of the score, so that the fields imaged
  have the scores of the whole tissue (a field of each stratum before a second of any);
- ``targeted``: the highest scores first;
- ``hybrid``: a random place, then the highest score left, in turn.

Outputs: ``found_<k>`` for ``COUNTS`` fields (a labelled cell was imaged), and with ``BUDGET``
fields ``share_ratio`` (the share of labelled cells imaged over the tissue's: 1 is right, above 1
too high), ``share_error`` (how far it is from 1, either way) and ``random_part_ratio``, the same
ratio from the fields of ``hybrid`` that were chosen at random (elsewhere, that of all fields).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from morphocoverage.retrospective.stage import dispersed_order

from .runner import Method, Module, Point, Rule, main
from .tissue import Imaged, acquire, tissue_from

BUDGET = 40
COUNTS = (5, 10, 20, 40)
ARTEFACT = (0.05, 4.0)  # the share of the places in the artefact, and its height in score SDs


@dataclass(frozen=True)
class Candidates:
    """The tissue, and what the overview shows of every place of its grid."""

    tissue: Imaged
    xy: np.ndarray
    score: np.ndarray


def simulate(params: dict[str, Any], rng: np.random.Generator) -> Candidates:
    """One piece of tissue and its overview."""
    tissue = acquire(tissue_from(params), rng)
    side = tissue.spec.positions
    xy = np.column_stack(np.unravel_index(np.arange(side**2), (side, side))).astype(float)
    signal = np.log(tissue.chance_per_field + 1e-4)
    spread = signal.std()
    signal = (signal - signal.mean()) / spread if spread > 1e-9 else np.zeros(len(signal))
    r = float(params.get("predictive", 0.0))
    score = r * signal + np.sqrt(1 - r**2) * rng.normal(size=len(signal))
    if params.get("artefact"):
        share, height = ARTEFACT
        quiet = np.flatnonzero(signal <= np.median(signal))
        distance = np.hypot(*(xy - xy[rng.choice(quiet)]).T)
        score[np.argsort(distance)[: round(share * len(score))]] += height
    return Candidates(tissue, xy, score)


Policy = Callable[[Candidates, np.random.Generator], np.ndarray]


def by_random(seen: Candidates, rng: np.random.Generator) -> np.ndarray:
    """Any place."""
    return rng.permutation(len(seen.score))[:BUDGET]


def by_distance(seen: Candidates, rng: np.random.Generator) -> np.ndarray:
    """Each as far as possible from those before."""
    return dispersed_order(seen.xy, int(rng.integers(len(seen.xy))))[:BUDGET]


def by_strata(seen: Candidates, rng: np.random.Generator) -> np.ndarray:
    """A random place of every stratum of the score, the strata in random order."""
    strata = np.array_split(np.argsort(seen.score), BUDGET)
    return np.array([rng.choice(strata[s]) for s in rng.permutation(BUDGET)])


def by_score(seen: Candidates, rng: np.random.Generator) -> np.ndarray:
    """The highest scores first."""
    return np.argsort(-seen.score, kind="stable")[:BUDGET]


def in_turn(seen: Candidates, rng: np.random.Generator) -> np.ndarray:
    """A random place, then the highest score left, in turn."""
    core = by_random(seen, rng)[: BUDGET // 2]
    top = [p for p in np.argsort(-seen.score, kind="stable") if p not in set(core)]
    return np.column_stack([core, top[: len(core)]]).reshape(-1)


def _scored(policy: Policy, random_part: slice) -> Callable:
    def run(seen: Candidates, context: dict[str, Any]) -> dict[str, float]:
        chosen = policy(seen, context["rng"])
        positive, cells = seen.tissue.counts_at(chosen)
        truth = seen.tissue.truth["prevalence"]
        ratio = positive.sum() / cells.sum() / truth
        part = positive[random_part].sum() / cells[random_part].sum() / truth
        found = {f"found_{k}": float(positive[:k].sum() > 0) for k in COUNTS}
        error = abs(ratio - 1)
        return {**found, "share_ratio": ratio, "share_error": error, "random_part_ratio": part}

    return run


METHODS = tuple(
    Method(name, _scored(policy, part), role, "main", rank, "share_ratio", intervals=False)
    for name, policy, part, role, rank in (
        ("random", by_random, slice(None), "comparator", 1),
        ("dispersed", by_distance, slice(None), "comparator", 1),
        ("representative", by_strata, slice(None), "candidate", 2),
        ("targeted", by_score, slice(None), "candidate", 2),
        ("hybrid", in_turn, slice(0, None, 2), "candidate", 3),
    )
)

NICHE = {"structure": "niche", "prevalence": 0.002, "niche_share": 0.02}
SCENARIOS: dict[str, dict[str, Any]] = {
    "even_tissue": {"structure": "uniform", "prevalence": 0.002, "predictive": 0.9},
    "gradient_seen": {"structure": "gradient", "prevalence": 0.002, "predictive": 0.9},
    "patches_seen": {"structure": "correlated", "prevalence": 0.002, "predictive": 0.9},
    "patches_weakly_seen": {"structure": "correlated", "prevalence": 0.002, "predictive": 0.3},
    "niche_seen": {**NICHE, "predictive": 0.9},
    "niche_weakly_seen": {**NICHE, "predictive": 0.3},
    "niche_not_seen": {**NICHE, "predictive": 0.0},
    "niche_seen_with_artefact": {**NICHE, "predictive": 0.9, "artefact": True},
    "niche_not_seen_with_artefact": {**NICHE, "predictive": 0.0, "artefact": True},
}

MODULE = Module(
    name="scout",
    title="fields chosen from an overview",
    simulate=simulate,
    points=tuple(Point(name, "stress", params) for name, params in SCENARIOS.items()),
    methods=METHODS,
    rules=(Rule("main", gate="", coverage=False, objective="share_error", maximise=False),),
)

if __name__ == "__main__":
    main("decisions.scout", sys.argv[1:])
