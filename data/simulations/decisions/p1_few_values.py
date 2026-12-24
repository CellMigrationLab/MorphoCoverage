"""The fewest values the exploratory test should run with: an addition to P1
(docs/common/validation.md; owner, 2026-12-22).

Aim: check the shipped limits, at least ``MIN_PER_REPEAT`` values in a typical repeat and
``MIN_VALUES`` in total on each side (``morphocoverage._too_few``). It selects nothing: every
point is a stress point, reported beside P1.

Data: ``scalar`` on ``design``, one value per row and no field or well effect (a western blot,
a qPCR), so that the test's own question, "do these values differ?", has a known answer. The
repeats differ, and a repeat's condition and control share that. ``values`` are the values a side
in each repeat; ``uneven`` divides them so that the repeats of one side do not hold as many.

Methods, each on every dataset, below the limits too:

- ``raw``: the randomization test of Cohen's d on the values pooled over the repeats;
- ``normalised``: the same on the values divided by the mean of their repeat's control;
- ``shipped``: the version the report reads (``contrast_cells.trusted_test``: normalised, and
  balanced when the repeats are uneven), its limits lifted;
- ``paired_t`` (reference): the test on the repeat means, from 3 repeats.

Outputs: ``p``, ``d`` (a test that cannot give a p counts as one that finds nothing, ``p = 1``,
with ``no_test = 1``) and ``allowed`` (1 where the shipped limits let the test run).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np

from morphocoverage._too_few import too_few_values
from morphocoverage.sampling_unit import contrast_cells
from morphocoverage.statistics import log_scale, paired_t, repeat_values

from .design import design_from
from .p1_repeat_inference import CENTRE
from .runner import Method, Module, Point, Rule, main
from .scalar import generate, scalar_from

N_PERMUTATIONS = 1_999
# One value per row: a repeat effect, no well or field effect.
VALUES = {**CENTRE, "fields": 1, "fixed_cells": True, "icc_well": 0.0, "icc_field": 0.0}
COUNTS = (1, 2, 3, 5, 10)
REPEATS = (1, 3, 4, 6)
Sides = tuple[dict[str, np.ndarray], dict[str, np.ndarray]]


def _uneven(sides: Sides, rng: np.random.Generator) -> Sides:
    """Each repeat keeps a random number of its values, at least one, on each side."""
    return tuple(  # type: ignore[return-value]
        {r: x[: rng.integers(1, len(x) + 1)] for r, x in side.items()} for side in sides
    )


def simulate(params: dict[str, Any], rng: np.random.Generator) -> Sides:
    """The values of the condition and of the control, by repeat."""
    objects = generate(design_from(params), scalar_from(params), rng).objects
    sides: Sides = tuple(  # type: ignore[assignment]
        {
            str(r): rows["x0"].to_numpy(dtype=float)
            for r, rows in objects[objects["condition"] == name].groupby("biological_repeat")
        }
        for name in ("treated", "control")
    )
    return _uneven(sides, rng) if params.get("uneven") else sides


def _found(sides: Sides, d: float, p: float) -> dict[str, float]:
    tested = bool(np.isfinite(p))
    return {
        "p": p if tested else 1.0,
        "d": d if np.isfinite(d) else 0.0,
        "no_test": float(not tested),
        "allowed": float(not too_few_values(*sides)),
    }


def _permutations(context: dict[str, Any]) -> int:
    return 99 if context["smoke"] else N_PERMUTATIONS


def _pooled(normalise: bool) -> Callable[[Sides, dict[str, Any]], dict[str, float]]:
    """The test on every value pooled, as given or divided by the repeat's control mean."""

    def run(sides: Sides, context: dict[str, Any]) -> dict[str, float]:
        both = sides
        if normalise:
            both = tuple(contrast_cells.normalised(side, sides[1]) for side in sides)
        if any(side is None for side in both):
            return _found(sides, np.nan, np.nan)
        treated, control = (np.concatenate(list(side.values())) for side in both)
        found = contrast_cells.cell_randomization(
            treated, control, _permutations(context), context["rng"]
        )
        return _found(sides, *found)

    return run


def shipped(sides: Sides, context: dict[str, Any]) -> dict[str, float]:
    """The package's version of the test, its limits lifted (see the module)."""
    with patch.object(contrast_cells, "too_few_values", lambda *_: False):
        found = contrast_cells.trusted_test(
            *sides, sides[1], _permutations(context), context["rng"]
        )
    return _found(sides, found["d"], found["p"])


def on_repeat_means(sides: Sides, context: dict[str, Any]) -> dict[str, float]:
    """The paired t-test on the repeat means, on the scale the package chooses."""
    means = [np.array([side[r].mean() for r in sides[0]]) for side in sides]
    every = np.concatenate([x for side in sides for x in side.values()])
    _, values, _ = repeat_values(*means, log_scale(every))
    return _found(sides, np.nan, paired_t(values) if len(values) >= 3 else np.nan)


METHODS = (
    Method("raw", _pooled(False), intervals=False),
    Method("normalised", _pooled(True), intervals=False),
    Method("shipped", shipped, role="ours", intervals=False),
    Method("paired_t", on_repeat_means, role="reference", intervals=False),
)

KINDS: dict[str, dict[str, Any]] = {
    "even": {},
    "uneven": {"uneven": True},
    "skewed": {"cv": 0.8},
    "uneven_skewed": {"uneven": True, "cv": 0.8},
}


def points() -> tuple[Point, ...]:
    """Every number of values a repeat at every number of repeats, without and with an effect
    of 1 SD; all stress points."""
    return tuple(
        Point(
            f"{kind}_{'effect' if effect else 'null'}_n{repeats}_values{count}",
            "stress",
            {**VALUES, **change, "repeats": repeats, "cells": float(count), "effect": effect},
            not effect,
            "effect" if effect else None,
        )
        for kind, change in KINDS.items()
        for effect in (0.0, 1.0)
        for repeats in REPEATS
        for count in COUNTS
    )


MODULE = Module(
    name="p1_few_values",
    title="the fewest values the exploratory test should run with",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    rules=(Rule("main", coverage=False),),
)

if __name__ == "__main__":
    main("decisions.p1_few_values", sys.argv[1:])
