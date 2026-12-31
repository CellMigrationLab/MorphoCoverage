"""What the exploratory test should shuffle: cells or whole fields, across all repeats or within
each: two additions to P1 (docs/common/validation.md; owner, 2026-12-22).

It selects nothing. The statistic is always the report's, Cohen's d on the cells pooled over the
repeats; only the labels that are shuffled differ, on values normalised to the control of their
repeat or raw:

- ``cells`` (the report): the labels of the cells, across all repeats
  (``contrast_cells.cell_randomization``);
- ``within``: the labels of the cells, within each repeat (``contrast_cells.balanced_draws``, the
  report's own test for unbalanced repeats; normalised, it divides again after each shuffle);
- ``fields``: whole fields, across all repeats (``_units.permutation_p``, each field a unit whose
  values are its cells).

Every repeat and field holds the same number of cells, so that nothing but the shuffling differs.
``stated`` to ``stated_high``, given with ``cells``, is the chance of p <= 0.05 without an effect
that the report's formula gives (``p1_repeat_inference.stated_chance``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from morphocoverage.sampling_unit._units import permutation_p
from morphocoverage.sampling_unit.contrast_cells import (
    balanced_draws,
    cell_randomization,
    normalised,
)

from .p1_repeat_inference import CENTRE, SHUFFLES, Compared, answer, compared, stated_chance
from .runner import Method, Module, Point

Test = Callable[[Compared, dict[str, Any]], dict[str, float]]


def _shuffles(context: dict[str, Any]) -> int:
    return 99 if context["smoke"] else SHUFFLES


def cells(normalise: bool) -> Test:
    """The labels of the cells shuffled across all repeats."""

    def run(data: Compared, context: dict[str, Any]) -> dict[str, float]:
        by_t, by_c = data.cells()
        if normalise:
            by_t, by_c = normalised(by_t, by_c), normalised(by_c, by_c)
        sides = (np.concatenate(list(side.values())) for side in (by_t, by_c))
        _, p = cell_randomization(*sides, _shuffles(context), context["rng"])
        low, high = stated_chance(data)
        return answer(p, stated=low, stated_high=high)

    return run


def within(normalise: bool) -> Test:
    """The labels of the cells shuffled within each repeat."""

    def run(data: Compared, context: dict[str, Any]) -> dict[str, float]:
        sides = (list(side.values()) for side in data.cells())
        return answer(balanced_draws(*sides, context["rng"], normalise)[1])

    return run


def fields(normalise: bool) -> Test:
    """Whole fields shuffled across all repeats."""

    def run(data: Compared, context: dict[str, Any]) -> dict[str, float]:
        means = {r: x.mean() if normalise else 1.0 for r, x in data.cells()[1].items()}
        units = [
            [list((f / means[r])[:, None]) for r, held in side.items() for f in held]
            for side in (data.treated, data.control)
        ]
        return answer(permutation_p(*units, True, _shuffles(context), context["rng"]))

    return run


METHODS = tuple(
    Method(
        f"{name}{'' if normalise else '_raw'}",
        test(normalise),
        "ours" if name == "cells" and normalise else "candidate",
        intervals=False,
    )
    for name, test in (("cells", cells), ("within", within), ("fields", fields))
    for normalise in (True, False)
)

EVEN = {**CENTRE, "fixed_cells": True}
VARIANCES = {
    "none": {"icc_field": 0.0, "icc_well": 0.0},
    "field": {"icc_well": 0.0},
    "repeat": {"icc_field": 0.0},
    "both": {},
}
SIZES = {
    "cells5": {"cells": 5.0},
    "cells80": {"cells": 80.0},
    "fields5": {"fields": 5},
    "fields30": {"fields": 30},
    "share_low": {"icc_field": 0.02},
    "share_high": {"icc_field": 0.3},
}


def points() -> tuple[Point, ...]:
    """What varies (nothing, the fields, the difference from repeat to repeat, both) and how much
    was imaged, at each number of repeats, without and with an effect of 0.5 SD. The difference
    varies between repeats through the one well a condition has in each."""
    return tuple(
        Point(
            f"{'effect' if effect else 'null'}_n{repeats}_{name}",
            "stress",
            {**EVEN, **change, "repeats": repeats, "effect": effect},
            not effect,
            "effect" if effect else None,
        )
        for effect in (0.0, 0.5)
        for repeats in (1, 3, 4, 6)
        for name, change in {**VARIANCES, **SIZES}.items()
    )


MODULE = Module(
    name="p1_shuffles",
    title="what the exploratory test shuffles",
    simulate=compared,
    points=points(),
    methods=METHODS,
    shows=("reject", "stated", "stated_high"),
)
