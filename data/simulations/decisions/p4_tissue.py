"""P4's stopping rules in tissue with structure: does "enough fields for the mean" still hold when
neighbouring fields resemble each other? (docs/common/validation.md; #262, #265).

Aim: a stress test of P4; it selects nothing. A piece of tissue (``tissue``) is imaged field by
field, at random, side by side (``raster``) or spread out (``dispersed``). At P4's looks (after
``FIRST`` fields, then every ``EVERY``, up to ``MAX_FIELDS``) each rule computes its interval of
the feature's mean and stops when the half-width is at most ``TOLERANCE`` SD of the cells.
The rules are P4's own candidates, with ``fixed_fields`` (always ``FIXED`` fields, its interval
that of ``cluster_se``) as the simplest alternative.

Beside them, the rules a live session runs by default (``Setup.stopping_rules``;
``ScalarPrecisionStrategy``, upper bound), called ``live_per_cell`` and ``live_per_field``, and
``live_both``, the session's own answer: stop only when both say so at the same field
(``results.combine_decisions``). After every field from the second, a rule stops when the upper
bound of one standard error of the mean, not of a 95% half-width, is at most 5% (or 2.5%) of the
mean. The feature is read with a mean of ``MEAN`` SD, so 5% of the mean is ``TOLERANCE``; a stop
is wrong when it misses by more than the rule's own tolerance. They give no interval.

Outputs: ``stopped``, ``fields``, ``false_stop`` (a stop whose mean misses the tissue's by more
than the tolerance), ``covered`` (the truth inside the interval at the stop) and
``covered_always`` (inside it at every look, stopped or not: what a confidence sequence
promises and an ordinary interval checked again and again does not).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from morphocoverage.strategies.scalar_precision import fov_averaging_cv, object_averaging_cv

from .candidates import sequential_rules as rules
from .p4_sequential import EVERY, FIRST, MAX_FIELDS, N_BOOT
from .p4_sequential import METHODS as P4_METHODS
from .runner import Method, Module, Point, Rule, main
from .sequential import schedule
from .tissue import Imaged, acquire, tissue_from

TOLERANCE = 0.1
FIXED = 20
MEAN = 2.0  # of the feature, in SD of the cells: a coefficient of variation of 50%
Interval = Callable[[list[np.ndarray], int, dict[str, Any]], tuple[float, float, float]]


def simulate(params: dict[str, Any], rng: np.random.Generator) -> Imaged:
    """One piece of tissue, imaged up to ``MAX_FIELDS`` fields."""
    return acquire(tissue_from({"fields": MAX_FIELDS, **params}), rng)


def _process(interval: Interval, fixed: int | None = None) -> Callable:
    """The sequential process of one rule (see the module)."""

    def run(data: Imaged, context: dict[str, Any]) -> dict[str, float]:
        values, truth = data.field_values(), data.truth["mean"]
        looks = schedule(len(values), FIRST, EVERY)
        always, kept = True, None
        for index, k in enumerate(looks):
            found = interval(values[:k], k, {**context, "look": index, "looks": looks})
            estimate, low, high = found
            always &= bool(low <= truth <= high)
            enough = max(estimate - low, high - estimate) <= TOLERANCE
            if kept is None and (k == fixed if fixed else enough):
                kept = (k, *found)
        stopped = kept is not None
        k, estimate, low, high = kept if kept else (looks[-1], *found)
        return {
            "stopped": float(stopped),
            "fields": float(k),
            "false_stop": float(stopped and abs(estimate - truth) > TOLERANCE),
            "covered": float(low <= truth <= high),
            "covered_always": float(always),
        }

    return run


def _live(unit: str, tolerance: float) -> Callable:
    """The process of a live session's rule per ``unit``, or of ``both`` (see the module)."""

    def run(data: Imaged, context: dict[str, Any]) -> dict[str, float]:
        values, truth = [v + MEAN for v in data.field_values()], data.truth["mean"] + MEAN
        sums = np.array([v.sum() for v in values])
        counts = np.array([len(v) for v in values])
        stopped, k = False, 1
        while not stopped and k < len(values):
            k += 1
            stopped = True
            if unit != "field":
                found = object_averaging_cv(np.concatenate(values[:k]))
                stopped = bool(found["cv_mean_upper_95"] <= tolerance)
            if stopped and unit != "cell":
                found = fov_averaging_cv(sums[:k], counts[:k])
                stopped = bool(found["cv_mean_upper_95"] <= tolerance)  # no bound yet: NaN, go on
        missed = abs(sums[:k].sum() / counts[:k].sum() - truth) > tolerance * truth
        return {
            "stopped": float(stopped),
            "fields": float(k),
            "false_stop": float(stopped and missed),
            "covered": np.nan,
            "covered_always": np.nan,
        }

    return run


def _boot(context: dict[str, Any]) -> int:
    return 20 if context["smoke"] else N_BOOT


INTERVALS: dict[str, Interval] = {
    "nested_bootstrap": lambda v, k, c: rules.nested_bootstrap(v, None, c["rng"], _boot(c)),
    "cluster_se": lambda v, k, c: rules.cluster_se(v),
    "block_bootstrap": lambda v, k, c: rules.block_bootstrap(v, c["rng"], _boot(c)),
    "bonferroni_looks": lambda v, k, c: rules.cluster_se(v, 1 - c["alpha"] / len(c["looks"])),
    "spending": lambda v, k, c: rules.cluster_se(
        v, rules.spending_levels(c["looks"], c["looks"][-1], c["alpha"])[c["look"]]
    ),
    "confidence_sequence": lambda v, k, c: rules.confidence_sequence(v, c["alpha"]),
}
LIVE = {
    f"live_{'both' if unit == 'both' else f'per_{unit}'}_{name}": _live(unit, tolerance)
    for unit in ("cell", "field", "both")
    for name, tolerance in (("5", 0.05), ("2_5", 0.025))
}
_ROLES = {m.name: (m.role, m.simplicity) for m in P4_METHODS}

METHODS = (
    *(
        Method(name, _process(run), _ROLES[name][0], "main", _ROLES[name][1], "fields")
        for name, run in INTERVALS.items()
    ),
    Method(
        "fixed_fields", _process(INTERVALS["cluster_se"], FIXED), "comparator", "main", 1, "fields"
    ),
    *(
        Method(name, run, "ours", "main", 1, "fields", intervals=False)
        for name, run in LIVE.items()
    ),
)

SCENARIOS = {
    "independent": {"feature_share": 0.0},
    "short_range": {"length": 1.0},
    "patchy": {"length": 3.0},
    "patchy_strong": {"length": 3.0, "feature_share": 0.3},
    "gradient": {"feature_share": 0.0, "feature_gradient": 1.0},
}


def points() -> tuple[Point, ...]:
    """Every scenario at every placement; all stress points."""
    return tuple(
        Point(f"{name}_{placement}", "stress", {**change, "placement": placement})
        for name, change in SCENARIOS.items()
        for placement in ("random", "raster", "dispersed")
    )


MODULE = Module(
    name="p4_tissue",
    title="sequential mean sufficiency in structured tissue",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    rules=(Rule("main", gate="false_stop", objective="fields", maximise=False),),
)

if __name__ == "__main__":
    main("decisions.p4_tissue", sys.argv[1:])
