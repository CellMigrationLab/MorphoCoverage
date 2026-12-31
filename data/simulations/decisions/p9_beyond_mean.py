"""P9, beyond the mean: does "its distribution differs" hold for one feature?
(docs/common/validation.md, module P9).

The report tests four statistics of a feature across the repeats, the spread and the 10%, 50% and
90% quantiles beyond the shift of the mean (``sampling_unit.distribution_contrast``), and says that
the distribution differs when any one has p at most 0.05, without a correction. Data: ``scalar``
on ``design``, one lognormal feature; ``part`` moves a share of the condition's cells only, by
``part_effect`` SD (their part of the values multiplied, as ``scalar``'s ratio effect).

Outputs: ``tested`` (0: too few repeats with enough cells),
``differs`` (any statistic), each statistic alone (``spread``, ``q10``, ``q50``, ``q90``)
and ``splits`` (the report says the cells may split in two).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from morphocoverage.metadata import CONDITION_COLUMN, REPEAT_COLUMN, REPEAT_GROUP_COLUMN
from morphocoverage.sampling_unit.distribution import STATISTICS, distribution_contrast

from .design import CONTROL, design_from
from .runner import Method, Module, Point
from .scalar import ScalarData, generate, scalar_from


def simulate(params: dict[str, Any], rng: np.random.Generator) -> ScalarData:
    """One data set (see the module)."""
    spec = scalar_from(params)
    data = generate(design_from(params), spec, rng)
    for table in (data.objects, data.fovs):  # the repeats are the same ones in every condition
        table[REPEAT_GROUP_COLUMN] = table[REPEAT_COLUMN]
    if params.get("part"):
        treated = (data.objects[CONDITION_COLUMN] != CONTROL).to_numpy()
        moved = treated & (rng.random(len(treated)) < params["part"])
        sigma = np.sqrt(np.log1p(spec.cv**2))
        data.objects.loc[moved, data.features[0]] *= np.exp(params["part_effect"] * sigma)
    return data


def as_reported(data: ScalarData, context: dict[str, Any]) -> dict[str, float]:
    """What the report says of the distribution."""
    result = distribution_contrast(
        data.objects,
        data.fovs,
        features=list(data.features),
        control={CONDITION_COLUMN: CONTROL},
        observation_unit="cell",
        random_state=int(context["rng"].integers(2**31)),
    )
    p = result.tests.set_index("statistic")["p"].reindex(list(STATISTICS))
    low = p <= context["alpha"]
    return {
        "tested": float(p.notna().any()),
        "differs": float(low.any()),
        **{name: float(low[name]) for name in STATISTICS},
        "splits": float(len(result.splits()) > 0),
    }


METHODS = (Method("as_reported", as_reported, role="ours", primary="differs", intervals=False),)
BASE: dict[str, Any] = {"distribution": "lognormal"}
# No change of shape: nothing, a moved mean, and designs that could pass for one.
SAME: dict[str, dict[str, Any]] = {
    "none": {},
    "mean_moves": {"effect": 1.0},
    "wells_differ": {"icc_well": 0.15},
    "fields_differ": {"icc_field": 0.3},
    "uneven": {"field_imbalance": 0.8, "cell_dispersion": 1.5},
    "fewer_cells": {"count_effect": 0.3},
    "skewed": {"distribution": "gamma", "cv": 0.8},
}
GATED = ("none", "wells_differ")  # 10,000 replicates, the others 1,000
DIFFERENT: dict[str, dict[str, Any]] = {
    "spread_1.25": {"heteroscedastic": 1.25},
    "spread_1.5": {"heteroscedastic": 1.5},
    "tenth_moves_2sd": {"part": 0.1, "part_effect": 2.0},
    "third_moves_2sd": {"part": 0.3, "part_effect": 2.0},
}


def points() -> tuple[Point, ...]:
    """Every design at 3, 4 and 6 repeats."""
    out = [
        Point(
            f"same_{name}_n{n}",
            "core" if name in GATED else "stress",
            {**BASE, "repeats": n, **change},
        )
        for n in (3, 4, 6)
        for name, change in SAME.items()
    ]
    out += [
        Point(f"differ_{name}_n{n}", "core", {**BASE, "repeats": n, **change}, False, name)
        for n in (3, 4, 6)
        for name, change in DIFFERENT.items()
    ]
    return tuple(out)


MODULE = Module(
    name="p9",
    title="differences beyond the mean",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    shows=("differs", *STATISTICS, "splits"),
)
