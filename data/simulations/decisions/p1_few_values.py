"""Few values: the fewest the exploratory test should run with, and repeats that hold very few
cells while the others hold many: two additions to P1 (docs/common/validation.md; owner,
2026-12-22).

Aim: check the shipped limits, at least ``MIN_PER_REPEAT`` values in a typical repeat and
``MIN_VALUES`` in total on each side (``morphocoverage._too_few``), and measure whether leaving out
a repeat far smaller than the others would help. It selects nothing: every point is a stress point,
reported beside P1.

Data: ``scalar`` on ``design``, one value per row and no field or well effect (a western blot,
a qPCR), so that the test's own question, "do these values differ?", has a known answer. The
repeats differ, and a repeat's condition and control share that. ``values`` are the values a side
in each repeat; ``uneven`` divides them so that the repeats of one side do not hold as many. In the
``small_*`` points a repeat holds ``MANY`` cells and the difference varies between repeats, as in
P1; ``small`` cells are kept in the first repeat (``repeat``), in the condition's side of it
(``side``) or in the condition in every repeat (``condition``, where no repeat stands out).

Methods, each on every dataset, below the limits too:

- ``raw``: the randomization test of Cohen's d on the values pooled over the repeats;
- ``normalised``: the same on the values divided by the mean of their repeat's control;
- ``shipped``: the version the report reads (``contrast_cells.trusted_test``: normalised, and
  balanced when the repeats are uneven), its limits lifted;
- ``paired_t``: the paired t-test on the repeat means, from 3 repeats;
- ``reproducible``: both at most 0.05, the paired one alone below the limits;
- ``shipped_left_out``, ``paired_t_left_out``, ``reproducible_left_out``: the same without the
  repeats the report warns of (``contrast_cells.few_repeats``: fewer than 5 cells or a quarter of
  the median repeat, while others hold more).

Outputs: ``p``, ``d`` (a test that cannot give a p counts as one that finds nothing, ``p = 1``,
with ``not_run = 1``) and ``allowed`` (1 where the shipped limits let the test run).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np

from morphocoverage._too_few import too_few_values
from morphocoverage.sampling_unit import contrast_cells
from morphocoverage.sampling_unit.contrast_repeats import MIN_REPEATS
from morphocoverage.statistics import log_scale, paired_t, repeat_values

from .design import design_from
from .p1_repeat_inference import CENTRE, answer
from .runner import Method, Module, Point
from .scalar import generate, scalar_from

N_PERMUTATIONS = 1_999
# One value per row: a repeat effect, no well or field effect.
VALUES = {**CENTRE, "fields": 1, "fixed_cells": True, "icc_well": 0.0, "icc_field": 0.0}
CENTRE_WELL = 0.05  # the variance share of the well, as in P1's centre
COUNTS = (1, 2, 3, 5, 10)
REPEATS = (1, 3, 4, 6)
MANY, SMALL = 200, (1, 2, 5, 10, 200)  # 200: no repeat is small
Sides = tuple[dict[str, np.ndarray], dict[str, np.ndarray]]


def _uneven(sides: Sides, rng: np.random.Generator) -> Sides:
    """Each repeat keeps a random number of its values, at least one, on each side."""
    return tuple(  # type: ignore[return-value]
        {r: x[: rng.integers(1, len(x) + 1)] for r, x in side.items()} for side in sides
    )


def _small(sides: Sides, few: int, where: str) -> Sides:
    """``sides`` with ``few`` cells left ``where`` the module says."""
    treated, control = (dict(side) for side in sides)
    first = next(iter(treated))
    for r in treated if where == "condition" else [first]:
        treated[r] = treated[r][:few]
    if where == "repeat":
        control[first] = control[first][:few]
    return treated, control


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
    if "small" in params:
        return _small(sides, params["small"], params["where"])
    return _uneven(sides, rng) if params.get("uneven") else sides


def _found(sides: Sides, d: float, p: float) -> dict[str, float]:
    allowed = float(not too_few_values(*sides))
    return answer(p, d=d if np.isfinite(d) else 0.0, allowed=allowed)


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
    return _found(sides, np.nan, paired_t(values) if len(values) >= MIN_REPEATS else np.nan)


def reproducible(sides: Sides, context: dict[str, Any]) -> dict[str, float]:
    """Both tests at most 0.05, or the paired one alone below the limits."""
    across = on_repeat_means(sides, context)
    if across["not_run"] or too_few_values(*sides):
        return across
    return _found(sides, np.nan, max(across["p"], shipped(sides, context)["p"]))


Test = Callable[[Sides, dict[str, Any]], dict[str, float]]


def _left_out(test: Test) -> Test:
    """``test`` without the repeats that hold very few cells on either side."""

    def run(sides: Sides, context: dict[str, Any]) -> dict[str, float]:
        few = contrast_cells.few_repeats(*({r: len(x) for r, x in s.items()} for s in sides))
        kept = [r for r in sides[0] if not any(r in side for side in few)]
        return test(tuple({r: side[r] for r in kept} for side in sides), context)

    return run


SHIPPED = {"shipped": shipped, "paired_t": on_repeat_means, "reproducible": reproducible}
METHODS = (
    Method("raw", _pooled(False), intervals=False),
    Method("normalised", _pooled(True), intervals=False),
    *(Method(name, test, role="ours", intervals=False) for name, test in SHIPPED.items()),
    *(Method(f"{n}_left_out", _left_out(t), intervals=False) for n, t in SHIPPED.items()),
)

KINDS: dict[str, dict[str, Any]] = {
    "even": {},
    "uneven": {"uneven": True},
    "skewed": {"cv": 0.8},
    "uneven_skewed": {"uneven": True, "cv": 0.8},
}


def points() -> tuple[Point, ...]:
    """Every number of values a repeat at every number of repeats, then the small repeats among
    large ones, without and with an effect of 1 SD; all stress points."""
    settings = {
        f"{kind}_{{}}_n{repeats}_values{count}": {**change, "repeats": repeats, "cells": count}
        for kind, change in KINDS.items()
        for repeats in REPEATS
        for count in COUNTS
    }
    centre = {"cells": MANY, "icc_well": CENTRE_WELL}
    settings |= {
        f"small_{where}_{{}}_n{repeats}_cells{few}": {
            **centre, "repeats": repeats, "small": few, "where": where
        }
        for where in ("repeat", "side", "condition")
        for repeats in REPEATS[1:]
        for few in SMALL
        if few < MANY or where == "repeat"
    }  # fmt: skip
    return tuple(
        Point(name.format(label), "stress", {**VALUES, **s, "effect": effect}, not effect, alt)
        for name, s in settings.items()
        for label, effect, alt in (("null", 0.0, None), ("effect", 1.0, "effect"))
    )


MODULE = Module(
    name="p1_few_values",
    title="the fewest values the exploratory test should run with",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    shows=("reject", "not_run", "allowed"),
)
