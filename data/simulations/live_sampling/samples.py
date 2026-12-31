"""The simulated experiment of both modes, and how an estimate from it is judged (PROTOCOL.md).

``Experiment`` makes six wells: three biological repeats, control and treated, one well each. A well
is the benchmark's tissue (``decisions.tissue``) with uneven density, field-to-field differences and
rare cells that look different. ``judged`` compares the cells a method imaged with all the cells
of the well, and tests the two conditions.
"""

from __future__ import annotations

import hashlib
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from decisions.runner import Point
from decisions.tissue import GRID, Imaged, _smooth, acquire, tissue_from
from scipy import stats

from morphocoverage._repeat_statistics import paired_t
from morphocoverage.statistics import ALPHA

FIELDS = 60  # the most fields of a well
MEAN = 2.0  # of the feature, in SD of the cells: 0.1 SD is 5% of it
TOLERANCE = 0.1
WIDER = 0.2  # the second tolerance, read beside the first
RARE_SHIFT = 2.0
QUANTILES = (0.1, 0.5, 0.9)
REPEATS = 3

USUAL: dict[str, Any] = {
    "structure": "correlated",
    "open_edges": True,
    "prevalence": 0.01,
    "cells": 80.0,  # before the thinning of ``_well``: about 45 stay
    "feature_share": 0.1,
    "field_sd": 0.15,
    "uneven": 0.5,
    "crowded": 0.1,
    "repeat_sd": 0.2,
    "well_sd": 0.1,
    "effect": 0.0,
}
EVEN = {"feature_share": 0.0, "field_sd": 0.0, "uneven": 0.0, "crowded": 0.0}
STRONG = {"feature_share": 0.3}
NICHE = {"structure": "niche", "prevalence": 0.005, "niche_share": 0.02}
EFFECT = {"effect": 0.4}


def points(scenarios: dict[str, dict[str, Any]]) -> tuple[Point, ...]:
    """The scenarios as design points of the benchmark's runner (250 experiments each). They carry
    a digest of this folder's code: a run made with other code is refused, not mixed."""
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name != "run.py":  # it reads results and makes none
            code.update(path.read_bytes())
    digest = code.hexdigest()
    return tuple(Point(n, "screening", {**p, "code": digest}) for n, p in scenarios.items())


def places(well: Imaged) -> np.ndarray:
    """The row and column of every field of the well."""
    n = well.spec.positions
    return np.column_stack(np.unravel_index(np.arange(n * n), (n, n)))


def equal_shares(table: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """One row at random from each of ``k`` groups of equal size, made by cutting ``table`` again
    and again across its widest column."""
    groups, picked = [(np.arange(len(table)), k)], []
    while groups:
        rows, parts = groups.pop()
        if parts == 1:
            picked.append(rng.choice(rows))
            continue
        rows = rows[np.argsort(table[rows, table[rows].std(axis=0).argmax()])]
        cut = round(len(rows) * (parts // 2) / parts)
        groups += [(rows[:cut], parts // 2), (rows[cut:], parts - parts // 2)]
    return np.array(picked)


def field_map(well: Imaged, rng: np.random.Generator) -> np.ndarray:
    """A smooth standard normal map over the well, read at the centre of every field."""
    n = well.spec.positions
    centre = ((np.arange(n) + 0.5) * GRID / n).astype(int)
    return _smooth(well.spec, rng)[np.ix_(centre, centre)].reshape(-1)


def _well(p: dict[str, Any], shift: float, rng: np.random.Generator) -> Imaged:
    """One well, ``shift`` SD from the mean: cells kept more often where the density is high."""
    whole = acquire(tissue_from({**p, "fields": FIELDS}), rng)
    density = field_map(whole, rng)
    kept = rng.random(len(whole.at)) < 0.5 * np.exp(p["uneven"] * density)[whole.at]
    at, labels = whole.at[kept], whole.labels[kept]
    of_field = p["crowded"] * density + p["field_sd"] * rng.normal(size=len(density))
    feature = MEAN + shift + whole.feature[kept] + of_field[at] + RARE_SHIFT * labels
    feature = np.maximum(feature, 0)  # the precision rules take no negative value
    return Imaged(whole.spec, labels, labels, feature, at, whole.chosen, whole.chance[kept])


class Experiment:
    """The wells (control and treated of each repeat in turn) and their truth."""

    def __init__(self, params: dict[str, Any], rng: np.random.Generator) -> None:
        self.params = {**USUAL, **params}
        self.wells: list[Imaged] = []
        for repeat, moved in enumerate(rng.normal(0, self.params["repeat_sd"], REPEATS)):
            for treated in (0, 1):
                here = self.params
                if here.get("mixed"):
                    here = {**here, **(STRONG if (repeat + treated) % 2 else EVEN)}
                shift = moved + rng.normal(0, here["well_sd"]) + treated * here["effect"]
                self.wells.append(_well(here, shift, rng))

    @cached_property
    def quantiles(self) -> list[np.ndarray]:
        """The true quantiles of every well."""
        return [np.quantile(w.feature, QUANTILES) for w in self.wells]


def cells_in(well: Imaged, fields: np.ndarray) -> np.ndarray:
    """The cells of ``fields``."""
    return np.flatnonzero(np.isin(well.at, fields))


def judged(
    data: Experiment, cells: list[np.ndarray], images: list[int], stopped: list[bool]
) -> dict[str, float]:
    """The measures of the protocol for the ``cells`` imaged in every well."""
    values = [w.feature[c] for w, c in zip(data.wells, cells, strict=True)]
    rare = [w.labels[c].mean() for w, c in zip(data.wells, cells, strict=True)]
    means = np.array([v.mean() for v in values])
    bias = means - [w.truth["mean"] for w in data.wells]
    off, off_wider = np.abs(bias) > TOLERANCE, np.abs(bias) > WIDER
    shape = [
        np.abs(np.quantile(v, QUANTILES) - t) for v, t in zip(values, data.quantiles, strict=True)
    ]
    control, treated = np.concatenate(values[::2]), np.concatenate(values[1::2])
    return {
        "images": float(np.mean(images)),
        "never_stopped": float(1 - np.mean(stopped)),
        "mean_error": float(np.abs(bias).mean()),
        "bias": float(bias.mean()),
        "wrong_stop": float((off & stopped).mean()),
        "off": float(off.mean()),
        "wrong_stop_0.2": float((off_wider & stopped).mean()),
        "off_0.2": float(off_wider.mean()),
        "shape_error": float(np.mean(shape)),
        "rare_missed": float(np.mean(np.array(rare) == 0)),
        "rare_share": float(
            np.mean([r / w.labels.mean() for r, w in zip(rare, data.wells, strict=True)])
        ),
        "claimed": float(paired_t(means[1::2] - means[::2]) <= ALPHA),
        "claimed_cells": float(stats.ttest_ind(treated, control, equal_var=False).pvalue <= ALPHA),
    }
