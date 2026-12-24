"""P6, rare frequency: how common is a rare, already labelled phenotype, and how sure is that?
(docs/common/validation.md, module P6; #614, #262, #195).

Aim: choose the 95% interval of the share of cells that carry the label (question ``share``) and
of the share of fields that hold such a cell (``occupancy``). They are two targets; neither says
whether the phenotype was *seen*, nor whether it differs between biological repeats. One sample
of tissue with known truth is imaged once (``tissue``); the label is given, never found here.

Outputs: ``missed`` (the truth outside the interval; the gate), ``width``, ``relative_width``
(over the truth; the objective), ``bias`` and ``none_seen`` (no labelled cell was imaged).

Core points: the label's place in the tissue varies at the same average share, with the fields
placed at random. Stress points: fields side by side, few fields, crowding, very rare labels, and
labels that are sometimes wrong: ``logit_corrected`` knows the two error rates, the others read
the recorded label.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from .candidates import share_intervals as intervals
from .runner import Method, Module, Point, Rule, main
from .tissue import Imaged, acquire, tissue_from

N_BOOT = 1000
CENTRE: dict[str, Any] = {"structure": "correlated", "prevalence": 0.02, "fields": 30}
Share = Callable[[np.ndarray, np.ndarray, dict[str, Any]], intervals.Interval]


def simulate(params: dict[str, Any], rng: np.random.Generator) -> Imaged:
    """One piece of tissue, imaged."""
    return acquire(tissue_from(params), rng)


def _scored(found: intervals.Interval, truth: float, positive: np.ndarray) -> dict[str, float]:
    estimate, low, high = found
    return {
        "missed": float(not low <= truth <= high),
        "width": high - low,
        "relative_width": (high - low) / truth if truth > 0 else np.nan,
        "bias": estimate - truth,
        "none_seen": float(positive.sum() == 0),
    }


def _share(interval: Share) -> Callable[[Imaged, dict[str, Any]], dict[str, float]]:
    def run(data: Imaged, context: dict[str, Any]) -> dict[str, float]:
        positive, cells = data.counts
        found = interval(positive, cells, {**context, "spec": data.spec})
        return _scored(found, data.truth["prevalence"], positive)

    return run


def _occupancy(interval: Callable) -> Callable[[Imaged, dict[str, Any]], dict[str, float]]:
    def run(data: Imaged, context: dict[str, Any]) -> dict[str, float]:
        positive = data.counts[0]
        found = interval(float((positive > 0).sum()), len(positive), context["alpha"])
        return _scored(found, data.truth["occupancy"], positive)

    return run


def bootstrap(p: np.ndarray, n: np.ndarray, context: dict[str, Any]) -> intervals.Interval:
    """Whole fields resampled."""
    draws = 50 if context["smoke"] else N_BOOT
    return intervals.field_bootstrap(p, n, context["rng"], draws, context["alpha"])


def label_errors(p: np.ndarray, n: np.ndarray, context: dict[str, Any]) -> intervals.Interval:
    """``logit_t``, corrected for the label's known error rates."""
    spec = context["spec"]
    found = intervals.logit_t(p, n, context["alpha"])
    return intervals.corrected(found, spec.sensitivity, spec.specificity)


def _plain(interval: Callable) -> Share:
    return lambda p, n, context: interval(p, n, context["alpha"])


METHODS = (
    *(
        Method(name, _share(run), role, "share", simplicity, "missed", intervals=False)
        for name, run, role, simplicity in (
            ("wilson_cells", _plain(intervals.wilson_cells), "comparator", 1),
            ("ratio_t", _plain(intervals.ratio_t), "candidate", 1),
            ("logit_t", _plain(intervals.logit_t), "candidate", 1),
            ("effective_size", _plain(intervals.effective_size), "candidate", 2),
            ("field_bootstrap", bootstrap, "candidate", 2),
            ("beta_binomial", _plain(intervals.beta_binomial), "candidate", 3),
            ("logit_corrected", label_errors, "candidate", 3),
        )
    ),
    *(
        Method(name, _occupancy(run), "candidate", "occupancy", 1, "missed", intervals=False)
        for name, run in (
            ("wilson_fields", intervals.wilson),
            ("clopper_pearson_fields", intervals.clopper_pearson),
        )
    ),
)

DEPARTURES = {
    "uniform": {"structure": "uniform"},
    "patchy": {},
    "gradient": {"structure": "gradient"},
    "niche": {"structure": "niche"},
    "prevalence_5pct": {"prevalence": 0.05},
    "fields60": {"fields": 60},
    "cells10": {"cells": 10.0},
}
STRESS = {
    "raster": {"placement": "raster"},
    "dispersed": {"placement": "dispersed"},
    "small_fields": {"field_side": 0.5, "fields": 120},
    "fields8": {"fields": 8},
    "prevalence_0p2pct": {"prevalence": 0.002},
    "niche_0p2pct": {"structure": "niche", "prevalence": 0.002, "niche_share": 0.02},
    "crowded": {"crowding": 1.0},
    "false_negatives": {"sensitivity": 0.8},
    "false_positives_0p1pct": {"specificity": 0.999},
    "false_positives_1pct": {"specificity": 0.99},
    "label_errors": {"sensitivity": 0.9, "specificity": 0.99},
}


def points() -> tuple[Point, ...]:
    """The design points of P6: each core point is gated and is its own class."""
    out = [
        Point(f"core_{name}", "core", {**CENTRE, **change}, True, name)
        for name, change in DEPARTURES.items()
    ]
    out += [Point(f"stress_{n}", "stress", {**CENTRE, **c}) for n, c in STRESS.items()]
    return tuple(out)


def _rule(question: str) -> Rule:
    return Rule(
        question,
        gate="missed",
        bound=0.070,
        coverage=False,
        objective="relative_width",
        maximise=False,
        gate_alternatives=True,
        tie=0.05,
    )


MODULE = Module(
    name="p6",
    title="rare frequency",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    rules=(_rule("share"), _rule("occupancy")),
)

if __name__ == "__main__":
    main("decisions.p6_rare_frequency", sys.argv[1:])
