"""P1, core repeat inference: how the report's two tests behave, one condition against its control
(docs/common/validation.md, module P1).

The owner has decided the tests; this module measures them and selects nothing. Data: ``scalar``
on ``design`` (one feature, two conditions). Methods, the package's own functions:

- ``exploratory`` (candidate): the randomization test on the cells in the version the report reads
  (``contrast_cells.trusted_test``), run from 2 values in a typical repeat and 5 in total;
  ``stated`` to ``stated_high`` is the chance of p <= 0.05 without an effect that the report's
  formula gives for the experiment (a range with one repeat), to hold against the measured one (the
  fields of a repeat taken as one well: with two wells it is above the page's);
- ``paired_t``: the paired t-test on the repeat means, on the scale the package chooses: log ratios
  to the control when every value is positive, else differences;
- ``reproducible``: both at most 0.05 (``p`` is the larger); the paired test alone where too few
  values left the other not run;
- ``paired_t_ratio``: the paired test on log ratios also for a feature with zeros, such as a
  count, which the exploratory test divides by its control and the paired one does not;
- ``paired_t_field``: every field counts the same instead of every cell.

``p`` is 1, and ``not_run`` 1, where a test is not run. The unpaired design (independent donors,
Welch's t-test) is measured in ``data/simulations/unpaired_welch.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from morphocoverage._repeat_statistics import has_negative
from morphocoverage.metadata import CONDITION_COLUMN, REPEAT_COLUMN
from morphocoverage.sampling_unit._cell_chance import TYPICAL_BETWEEN, equal_sides
from morphocoverage.sampling_unit._discovery_tests import field_error
from morphocoverage.sampling_unit.contrast_cells import (
    chance_without_effect,
    effective_per_well,
    trusted_test,
)
from morphocoverage.sampling_unit.contrast_repeats import MIN_REPEATS
from morphocoverage.statistics import cohen_d, log_scale, paired_t, repeat_effect, repeat_values

from .design import FIELD_COLUMN, design_from, latin_hypercube
from .runner import Method, Module, Point
from .scalar import generate, scalar_from

FEATURE, TREATED, CONTROL = "x0", "treated", "control"
SHUFFLES = 999  # the report takes 9,999: only a p very close to 0.05 can differ
CENTRE: dict[str, Any] = {"distribution": "lognormal", "cv": 0.3}
Fields = dict[str, list[np.ndarray]]


@dataclass(frozen=True)
class Compared:
    """One dataset: the values of each side by repeat and field, and the true log ratio and
    difference of the cell- and field-weighted means. The exploratory test is run once, on its
    own ``seed``, for the methods that read it."""

    treated: Fields
    control: Fields
    truth: dict[tuple[str, str], float]
    seed: int
    shuffles: int = SHUFFLES

    def cells(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """The values of each side by repeat, in the repeats that hold both."""
        both = [r for r in self.treated if r in self.control]
        return tuple(  # type: ignore[return-value]
            {r: np.concatenate(side[r]) for r in both} for side in (self.treated, self.control)
        )

    @cached_property
    def values(self) -> np.ndarray:
        """Every value of the feature."""
        return np.concatenate([x for side in self.cells() for x in side.values()])

    @cached_property
    def exploratory(self) -> dict[str, Any]:
        """The report's exploratory test."""
        by_t, by_c = self.cells()
        signed = has_negative(self.values)
        rng = np.random.default_rng(self.seed)
        return trusted_test(by_t, by_c, by_c, self.shuffles, rng, signed=signed)


def compared(params: dict[str, Any], rng: np.random.Generator) -> Compared:
    """One dataset of a point."""
    data = generate(design_from(params), scalar_from(params), rng)
    sides: dict[str, Fields] = {TREATED: {}, CONTROL: {}}
    keys = [CONDITION_COLUMN, REPEAT_COLUMN, FIELD_COLUMN]
    for (condition, repeat, _), values in data.objects.groupby(keys, sort=False)[FEATURE]:
        sides[condition].setdefault(repeat, []).append(values.to_numpy(dtype=float))
    truth = {
        (weighting, scale): value
        for (_, _, weighting, scale), value in data.truth.items()
        if weighting != "well"
    }
    return Compared(sides[TREATED], sides[CONTROL], truth, int(rng.integers(2**32)))


def stated_chance(data: Compared) -> tuple[float, float]:
    """The chance of p <= 0.05 without an effect by the report's formula: the variation of d
    between repeats less what its fields explain (``field_error``, in place of the page's
    bootstrap), or the range the page assumes with one repeat."""
    by_t, by_c = data.cells()
    sizes = [effective_per_well([len(x) for x in side.values()]) for side in (by_t, by_c)]
    spread = list(TYPICAL_BETWEEN)
    if len(by_t) > 1:
        d, within = [], []
        for r in by_t:
            pooled = (by_t[r].var(ddof=1) + by_c[r].var(ddof=1)) / 2
            errors = (field_error([side[r]]) for side in (data.treated, data.control))
            d.append(cohen_d(by_t[r], by_c[r]))
            within.append(sum(e**2 for e in errors) / pooled)
        spread = [float(np.sqrt(max(0.0, np.var(d, ddof=1) - np.mean(within))))] * 2
    low, high = (chance_without_effect(equal_sides(*sizes), s) for s in spread)
    return low, high


def answer(p: float, **more: float) -> dict[str, float]:
    """The outputs of a test: without a p it finds nothing (``p`` 1) and was ``not_run``."""
    ran = bool(np.isfinite(p))
    return {"p": float(p) if ran else 1.0, "not_run": float(not ran), **more}


def exploratory(data: Compared, context: dict[str, Any]) -> dict[str, float]:
    """The randomization test on the cells, as the report reads it."""
    low, high = stated_chance(data)
    return answer(data.exploratory["p"], stated=low, stated_high=high)


def _paired(data: Compared, weighting: str, log: bool) -> dict[str, float]:
    by_t, by_c = data.cells()
    if weighting == "field":
        sides = ({r: [f.mean() for f in side[r]] for r in by_t} for side in
                 (data.treated, data.control))  # fmt: skip
        by_t, by_c = sides
    means = (np.array([np.mean(side[r]) for r in by_t]) for side in (by_t, by_c))
    scale, values, _ = repeat_values(*means, log)
    if len(values) < MIN_REPEATS:
        return answer(np.nan)
    interval = repeat_effect(scale, values)
    ends = np.array([interval["ci_low"], interval["ci_high"]])
    low, high = np.log(ends) if log else ends
    truth = data.truth[weighting, "ratio" if log else "difference"]
    estimate = float(values.mean())
    return answer(paired_t(values), estimate=estimate, lo=low, hi=high, truth=truth)


def paired(data: Compared, context: dict[str, Any]) -> dict[str, float]:
    """The paired t-test on the repeat means, as the report reads it."""
    return _paired(data, "cell", log_scale(data.values))


def paired_ratio(data: Compared, context: dict[str, Any]) -> dict[str, float]:
    """The same on log ratios whenever no value is negative and every mean is above 0."""
    positive = all(x.mean() > 0 for side in data.cells() for x in side.values())
    return _paired(data, "cell", positive and not has_negative(data.values))


def paired_field(data: Compared, context: dict[str, Any]) -> dict[str, float]:
    """The same with every field counting alike."""
    return _paired(data, "field", log_scale(data.values))


def reproducible(data: Compared, context: dict[str, Any]) -> dict[str, float]:
    """Both tests at most 0.05, or the paired one alone where the other was not run."""
    across, first = paired(data, context), data.exploratory
    if across["not_run"] or first["too_few"]:
        return {name: across[name] for name in ("p", "not_run")}
    return answer(max(across["p"], answer(first["p"])["p"]))


TESTS: tuple[tuple[str, Callable[..., dict[str, float]], str, bool], ...] = (
    ("exploratory", exploratory, "ours", False),
    ("paired_t", paired, "ours", True),
    ("reproducible", reproducible, "ours", False),
    ("paired_t_ratio", paired_ratio, "comparator", True),
    ("paired_t_field", paired_field, "comparator", True),
)
METHODS = tuple(Method(n, run, role, intervals=given) for n, run, role, given in TESTS)

# Grid A: the centre at each number of repeats, then one factor at a time.
DEPARTURES = {
    "centre": {},
    "wells2": {"wells": 2},
    "fields5": {"fields": 5},
    "fields30": {"fields": 30},
    "cells5": {"cells": 5.0},
    "cells80": {"cells": 80.0},
    "icc_low": {"icc_field": 0.02},
    "icc_high": {"icc_field": 0.3},
    "unbalanced": {"field_imbalance": 0.5, "cell_dispersion": 1.0},
    "skewed": {"cv": 0.8},
}
ALTERNATIVES = {
    "multiplicative": [{"scale": "ratio", "effect": e} for e in (0.5, 1.0)],
    "additive": [
        {"distribution": "normal", "scale": "difference", "effect": e} for e in (0.5, 1.0)
    ],
    "heterogeneous": [{"scale": "ratio", "effect": 1.0, "effect_sd": 0.5}],
    "unbalanced": [
        {"scale": "ratio", "effect": 0.75, "field_imbalance": 0.5, "cell_dispersion": 1.0}
    ],
}
STRESS = {
    "extreme_repeat": {"extreme_repeat": 2.0},
    "faulty_well": {"wells": 2, "faulty_well": 3.0},
    "heavy_tails": {"distribution": "t3"},
    "skewed_gamma": {"distribution": "gamma", "cv": 1.0},
    "informative_size": {"informative_size": 0.8},
    "near_zero": {"distribution": "near_zero"},
    "background": {"distribution": "background"},
    "zero_inflated": {"distribution": "zero_inflated", "level": 3.0},
    "zero_inflated_effect": {"distribution": "zero_inflated", "level": 3.0, "effect": 1.0},
    "bounded": {"distribution": "bounded"},
    "saturated": {"distribution": "saturated"},
    "unrecorded_wells": {"wells": 2, "wells_recorded": False, "icc_well": 0.15},
    "mnar": {"missing": "mnar", "missing_rate": 0.3},
    "severe_imbalance": {"field_imbalance": 1.0, "cell_dispersion": 2.0},
    "confounded_session": {"sessions": "confounded", "gap": 2.0},
    "heteroscedastic": {"heteroscedastic": 2.0},
    "segmentation_failure": {"segmentation_loss": 0.3},
    "qc_exclusion": {"missing": "condition", "missing_rate": 0.3},
    "plates": {"sessions": "plates", "plate_sd": 0.3},
    "cell_number": {"count_effect": 0.5},
    "empty_fields_absent": {"empty_fields": 0.2, "empty_recorded": False},
}
WITH_EFFECT = ("zero_inflated_effect", "heteroscedastic")  # the others: no effect on the mean
SCREENING = {
    "repeats": (3, 6),
    "wells": (1, 2),
    "fields": (5, 30),
    "cells": (5.0, 80.0),
    "icc_field": (0.02, 0.3),
    "icc_well": (0.0, 0.15),
    "field_imbalance": (0.0, 0.8),
    "cv": (0.2, 0.8),
}


def points() -> tuple[Point, ...]:
    """The design points of P1: core nulls, core alternatives, stress, screening."""
    out = []
    for n in (3, 4, 6):
        for name, change in DEPARTURES.items():
            out.append(Point(f"core_null_n{n}_{name}", "core", {**CENTRE, "repeats": n, **change}))
    for label, settings in ALTERNATIVES.items():
        for n in (3, 4, 6):
            for i, change in enumerate(settings):
                params = {**CENTRE, "repeats": n, **change}
                out.append(Point(f"core_{label}_n{n}_{i}", "core", params, False, label))
    for name, change in STRESS.items():
        params = {**CENTRE, "repeats": 4, **change}
        out.append(Point(f"stress_{name}", "stress", params, name not in WITH_EFFECT))
    for i, change in enumerate(latin_hypercube(SCREENING, 32, seed=101)):
        out.append(Point(f"screen_{i:02d}", "screening", {**CENTRE, **change}))
    return tuple(out)


MODULE = Module(
    name="p1",
    title="core repeat inference",
    simulate=compared,
    points=points(),
    methods=METHODS,
    shows=("reject", "not_run", "covered", "length", "deviation", "stated", "stated_high"),
)
