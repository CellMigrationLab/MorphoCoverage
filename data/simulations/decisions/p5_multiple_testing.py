"""P5, many features: how many false candidates and false reproducible results a report holds
(docs/common/validation.md, module P5).

No p-value is corrected for the number of tests (owner, 2026-12-28), so this module gates nothing:
it counts, by number of features. One report compares ``conditions`` conditions with one shared
control over ``features`` features in ``repeats`` repeats, one well a side, ``FIELDS`` fields of
``CELLS`` cells. A cell's value is ``exp(s L)``, ``L`` of variance 1 made of the repeat, the well,
the field and the cell with P1's shares (``design`` centre), so the values are lognormal with the CV
of P1; the features correlate by ``correlation`` at every level. A ``nonnull`` share of the
features carries an effect of ``effect`` SD in every condition.

The report's own rules on every feature: the exploratory test on the cells pooled, each divided by
the mean of the control of its repeat, and the paired t-test on the log ratios of the repeat means;
a candidate has the first p at most 0.05, a reproducible result both. With 900 cells or more
a side the randomization p is that of the t-test on the same values to within its own
scatter, so the t-test stands for it here (a test compares them with the package's function).

Outputs, per report: ``candidates`` and ``reproducible`` (all of them), ``false_candidates`` and
``false_reproducible`` (features without an effect), ``any_false_candidate`` and
``any_false_reproducible``, ``wrong_candidates`` and ``wrong_reproducible`` (the false among those
found, 0 without any) and, with an effect, ``found_candidates`` and ``found_reproducible`` (the
share of the real effects found). The summary also gives the 90th percentile of the counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from .runner import Method, Module, Point

FIELDS, CELLS = 15, 20
CV = 0.3
SHARES = {"repeat": 0.2, "well": 0.05, "field": 0.1}  # P1's centre; the cell has the rest
DEFAULTS: dict[str, Any] = {
    "repeats": 4,
    "conditions": 1,
    "features": 100,
    "nonnull": 0.0,
    "effect": 0.5,
    "correlation": 0.5,
    "well": SHARES["well"],
}


@dataclass(frozen=True)
class Report:
    """One report's p-values (conditions x features) and the features with an effect."""

    exploratory: np.ndarray
    paired: np.ndarray
    nonnull: np.ndarray


def _normal(
    rng: np.random.Generator, shape: tuple[int, ...], correlation: float, share: float
) -> np.ndarray:
    """Normal values of variance ``share``, correlated along the last axis (the features)."""
    shared = np.sqrt(correlation) * rng.standard_normal((*shape[:-1], 1), dtype=np.float32)
    own = np.sqrt(1 - correlation) * rng.standard_normal(shape, dtype=np.float32)
    return np.float32(np.sqrt(share)) * (shared + own).astype(np.float32)


def values(s: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The values, of shape (sides, repeats, cells of a well, features) with the control first,
    and which features carry the effect."""
    n, k, m, rho = int(s["repeats"]), int(s["conditions"]) + 1, int(s["features"]), s["correlation"]
    nonnull = np.arange(m) < round(s["nonnull"] * m)
    latent = _normal(rng, (1, n, 1, m), rho, SHARES["repeat"])
    latent = latent + _normal(rng, (k, n, 1, m), rho, s["well"])
    fields = _normal(rng, (k, n, FIELDS, m), rho, SHARES["field"])
    residual = 1 - SHARES["repeat"] - SHARES["field"] - s["well"]
    cells = _normal(rng, (k, n, FIELDS * CELLS, m), rho, residual)
    cells += np.repeat(fields, CELLS, axis=2) + latent
    cells[1:] += (s["effect"] * nonnull).astype(np.float32)
    cells *= np.float32(np.sqrt(np.log1p(CV**2)))
    return np.exp(cells, out=cells), nonnull


def tests(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The exploratory and the paired p of every condition and feature of ``values``."""
    means = y.mean(axis=2, dtype=float)
    control = means[0]
    squares = np.square(y).mean(axis=2, dtype=float) / control**2
    ratios = means / control
    size = y.shape[1] * y.shape[2]
    mean = ratios.mean(axis=1)
    sd = np.sqrt((squares.mean(axis=1) - mean**2) * size / (size - 1))
    exploratory = stats.ttest_ind_from_stats(mean[1:], sd[1:], size, mean[0], sd[0], size).pvalue
    return exploratory, stats.ttest_1samp(np.log(ratios[1:]), 0.0, axis=1).pvalue


def simulate(params: dict[str, Any], rng: np.random.Generator) -> Report:
    """One report (see the module)."""
    y, nonnull = values({**DEFAULTS, **params}, rng)
    return Report(*tests(y), nonnull)


def as_reported(data: Report, context: dict[str, Any]) -> dict[str, float]:
    """What the report says without any correction, held against the truth."""
    candidate = data.exploratory <= context["alpha"]
    both = candidate & (data.paired <= context["alpha"])
    out: dict[str, float] = {}
    for one, many, found in (
        ("candidate", "candidates", candidate),
        ("reproducible", "reproducible", both),
    ):
        false = int(found[:, ~data.nonnull].sum())
        out |= {
            many: float(found.sum()),
            f"false_{many}": float(false),
            f"any_false_{one}": float(false > 0),
            f"wrong_{many}": false / max(1, int(found.sum())),
        }
        if data.nonnull.any():
            out[f"found_{many}"] = float(found[:, data.nonnull].mean())
    return out


METHODS = (
    Method("as_reported", as_reported, role="ours", primary="false_reproducible", intervals=False),
)
STRESS = {
    "three_conditions": {"conditions": 3},
    "ten_conditions": {"conditions": 10},
    "repeats_alike": {"well": 0.0},
    "repeats_vary_more": {"well": 0.15},
    "near_copies": {"correlation": 0.9},
}


def points() -> tuple[Point, ...]:
    """Every number of features, of repeats, share with an effect and correlation; then one
    factor at a time around 100 features, 4 repeats and no effect."""
    out = [
        Point(
            f"m{features}_n{repeats}_effects{round(100 * share)}_rho{round(10 * rho)}",
            "core",
            {"features": features, "repeats": repeats, "nonnull": share, "correlation": rho},
            False,
            "with_effects" if share else None,
        )
        for share in (0.0, 0.2)
        for repeats in (3, 4, 6)
        for rho in (0.0, 0.5)
        for features in (10, 30, 100, 300, 1000)
    ]
    out += [Point(f"stress_{name}", "stress", change) for name, change in STRESS.items()]
    return tuple(out)


MODULE = Module(
    name="p5",
    title="false results of a report, by number of features",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    shows=(
        "false_candidates",
        "false_candidates_p90",
        "any_false_candidate",
        "wrong_candidates",
        "found_candidates",
        "false_reproducible",
        "false_reproducible_p90",
        "any_false_reproducible",
        "wrong_reproducible",
        "found_reproducible",
    ),
)
