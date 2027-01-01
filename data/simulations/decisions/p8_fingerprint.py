"""P8, the covariance fingerprint: does "is it measured precisely enough?" hold?
(docs/common/validation.md, module P8).

One well of ``fields`` fields. The report estimates the error of the covariance of the
standardised features from random halves of the fields (``workflows._enough_targets``) and answers
yes when it is within the tolerance. Here the true error is known: the same metric
(``CovarianceError``) against ``REFERENCE`` fields of the same tissue. Data: ``scalar`` on
``design``, correlated features. The question is asked of the well imaged, so the wells do not
differ (``icc_well`` and ``icc_repeat`` 0): the tissue is the well's own, but for ``another_well``,
where it is that of other wells and repeats.

Outputs: ``said`` and ``true`` (the errors), ``ratio`` (said over true), and by tolerance
(``TOLERANCES``) ``yes_20`` (the report says enough), ``enough_20`` (the true error is within it)
and ``wrong_yes_20`` (it says enough and the true error is larger).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from morphocoverage import validate_input_tables
from morphocoverage.evaluator import FovSubsets
from morphocoverage.multivariate_outcomes import CovarianceError
from morphocoverage.retrospective.criteria import OutcomeCriterion
from morphocoverage.workflows._enough_targets import _estimate, _split_errors

from .design import design_from
from .runner import Method, Module, Point
from .scalar import generate, scalar_from

REFERENCE = 1500
TOLERANCES = (0.1, 0.2, 0.3)
FIELDS = (6, 10, 15, 30, 60)


@dataclass(frozen=True)
class Well:
    """The fields imaged (``seen``) and those that stand for the tissue (``tissue``)."""

    seen: Any
    tissue: Any


def _table(params: dict[str, Any], rng: np.random.Generator) -> Any:
    one = {"repeats": 1, "conditions": ("control",), "wells_recorded": False}
    data = generate(design_from({**params, **one}), scalar_from(params), rng)
    return validate_input_tables(data.objects, fovs=data.fovs, feature_cols=list(data.features))


@lru_cache(maxsize=2)
def _tissue(key: str) -> Any:
    return _table({**json.loads(key), "fields": REFERENCE}, np.random.default_rng(1))


def simulate(params: dict[str, Any], rng: np.random.Generator) -> Well:
    """One well, and its tissue (the same for every replicate of a design)."""
    tissue = {k: v for k, v in params.items() if k != "fields"}
    return Well(_table(params, rng), _tissue(json.dumps(tissue, sort_keys=True)))


def as_reported(data: Well, context: dict[str, Any]) -> dict[str, float]:
    """The report's estimate of the error, held against the true one."""
    metric = CovarianceError(tuple(data.seen.feature_cols), True)
    criterion = OutcomeCriterion(metric, TOLERANCES[0], "lower_is_better", "covariance")
    n = len(data.seen.fovs)
    errors, splits = _split_errors(criterion, FovSubsets(data.seen), n, context["rng"])
    said = _estimate(errors, splits, n, TOLERANCES[0])["error"]
    true = metric.evaluate(data.tissue, data.seen)
    true = np.nan if true is None else float(true)
    out = {"said": float(said), "true": true, "ratio": float(said) / true}
    for tolerance in TOLERANCES:
        name = f"{round(100 * tolerance)}"
        out[f"yes_{name}"] = float(said <= tolerance)
        out[f"enough_{name}"] = float(true <= tolerance)
        out[f"wrong_yes_{name}"] = float(said <= tolerance < true)
    return out


METHODS = (Method("as_reported", as_reported, role="ours", primary="said", intervals=False),)
BASE: dict[str, Any] = {
    "distribution": "lognormal",
    "features": 10,
    "correlation": 0.5,
    "icc_well": 0.0,
    "icc_repeat": 0.0,
}
CHANGES: dict[str, dict[str, Any]] = {
    "centre": {},
    "normal": {"distribution": "normal"},
    "heavy_tails": {"distribution": "t3"},
    "very_skewed": {"cv": 0.8},
    "fields_differ": {"icc_field": 0.3},
    "side_by_side": {"icc_field": 0.3, "autocorrelation": 0.8},
    "few_cells": {"cells": 5.0},
    "30_features": {"features": 30},
    "another_well": {"icc_well": 0.05, "icc_repeat": 0.2},
}


def points() -> tuple[Point, ...]:
    """Each tissue at each number of fields."""
    return tuple(
        Point(f"{name}_f{n}", "stress", {**BASE, **change, "fields": n}, False)
        for name, change in CHANGES.items()
        for n in FIELDS
    )


MODULE = Module(
    name="p8",
    title="the covariance fingerprint, and its answer to 'enough?'",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    shows=("said", "true", "ratio", *(f"{k}_20" for k in ("yes", "enough", "wrong_yes"))),
)
