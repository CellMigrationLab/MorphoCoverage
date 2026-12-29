"""Mode A: one field at a time, and when to stop (PROTOCOL.md).

The rules are the package's own, replayed field by field as in a live session
(``morphocoverage.sequential``), none allowed to say "enough" before ``LEAST`` fields. A rule made
of several strategies stops when all of them say so after the same field.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from decisions.candidates.sequential_rules import confidence_sequence
from decisions.runner import Method, Module

from morphocoverage import ObjectiveConfig, RareTarget
from morphocoverage._stopping_settings import MIN_FOVS as LEAST
from morphocoverage.sequential import _evaluate_prefixes
from morphocoverage.strategies import (
    DescriptorPlateauStrategy,
    DescriptorSpreadStrategy,
    FOVBootstrapStrategy,
    FOVIncidencePlanStrategy,
    RareIncidenceStrategy,
    SamplingStrategy,
    ScalarPrecisionStrategy,
    SupportNoveltyStrategy,
)
from morphocoverage.workflows import default_novelty

from .samples import (
    EFFECT,
    EVEN,
    FIELDS,
    NICHE,
    STRONG,
    TOLERANCE,
    Experiment,
    cells_in,
    judged,
    points,
)

FIXED = tuple(range(5, FIELDS + 1, 5))
MARKER = 5.0  # the second feature: a stain of the rare cells, in SD, read by the novelty rule
DRAWS = 100  # of the two rules that resample
TARGET = RareTarget(
    detection_probability=0.95, min_fov_occurrences=1, phenotype="rare", fov_incidence=0.1
)


def _precision(target: float) -> tuple[SamplingStrategy, ...]:
    """The live default at ``target``: per cell and per field, both must agree."""
    return tuple(ScalarPrecisionStrategy("size", target, u, "upper_95") for u in ("object", "fov"))


_NEW = default_novelty(("size", "marker"))
_PLAN = FOVIncidencePlanStrategy()
TOGETHER = {  # read after every field, since all must agree after the same one
    "live_default": _precision(0.05),
    "live_half": _precision(0.025),
    "live_and_rare_plan": (*_precision(0.05), _PLAN),
}
ALONE = {  # replayed to their first stop only
    "rare_plan": _PLAN,
    "rare_incidence": RareIncidenceStrategy("rare", 1.0, 1.0, 0.05),
    "field_bootstrap": FOVBootstrapStrategy(
        "centroid", TOLERANCE / 1.96, None, DRAWS, 0, LEAST, features=("size",)
    ),
    "plateau": DescriptorPlateauStrategy("size", TOLERANCE, 5, "order"),
    "spread": DescriptorSpreadStrategy("size", TOLERANCE, "fov", DRAWS, 0),
    "novelty": SupportNoveltyStrategy(
        _NEW.epsilon, 0.25, _NEW.min_other_fovs, _NEW.transform, _NEW.min_fovs,
        _NEW.min_novel_observations,
    ),
}  # fmt: skip


class Acquired(Experiment):
    """An experiment imaged field by field, and where every rule stops in each well."""

    def __init__(self, params: dict[str, Any], rng: np.random.Generator) -> None:
        super().__init__(params, rng)
        self._noise = rng.spawn(1)[0]

    def _tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        objects, fovs = [], []
        for number, well in enumerate(self.wells):
            cells = cells_in(well, well.chosen)
            marker = MARKER * well.labels[cells] + self._noise.normal(size=len(cells))
            objects.append(
                pd.DataFrame(
                    {"well": number, "position_id": well.at[cells], "size": well.feature[cells],
                     "marker": marker, "rare": well.labels[cells]}
                )
            )  # fmt: skip
            fovs.append(
                pd.DataFrame({"well": number, "position_id": well.chosen, "order": range(FIELDS)})
            )
        return pd.concat(objects, ignore_index=True), pd.concat(fovs, ignore_index=True)

    @cached_property
    def stops(self) -> dict[str, list[int | None]]:
        """Per rule, the field after which it stops in each well (``None``: never)."""
        objects, fovs = self._tables()
        steps: dict[tuple[str, int], set[int]] = {}
        together = {s.config_id: s for rules in TOGETHER.values() for s in rules}
        for rules, only in ((list(together.values()), None), (list(ALONE.values()), "rule")):
            for found in _evaluate_prefixes(
                objects, fovs, strategies=rules, feature_cols=["size", "marker"],
                acquisition_order_col="order", objective=ObjectiveConfig("balanced", rare=TARGET),
                fov_col="position_id", group_cols=["well"], min_fovs=LEAST, incremental=False,
                observation_unit="cell", n_jobs=1, stops_only=only,
            ):  # fmt: skip
                if found.result.rule_decision == "stop":
                    key = (found.result.config_id, int(found.result.group["well"]))
                    steps.setdefault(key, set()).add(found.step)
        named = {**TOGETHER, **{name: (rule,) for name, rule in ALONE.items()}}
        wells = range(len(self.wells))
        stops = {
            name: [
                min(
                    set.intersection(*(steps.get((s.config_id, w), set()) for s in rules)),
                    default=None,
                )
                for w in wells
            ]
            for name, rules in named.items()
        }
        return {**stops, "confidence_sequence": [_always_valid(self.wells[w]) for w in wells]}


def _always_valid(well: Any) -> int | None:
    """The first field after which the confidence sequence is within the tolerance."""
    values = well.field_values()
    for k in range(LEAST, FIELDS + 1):
        mean, low, _ = confidence_sequence(values[:k])
        if mean - low <= TOLERANCE:
            return k
    return None


def _method(name: str, fixed: int | None = None) -> Method:
    def run(data: Acquired, context: dict[str, Any]) -> dict[str, float]:
        stops = [fixed] * len(data.wells) if fixed else data.stops[name]
        images = [k or FIELDS for k in stops]
        cells = [cells_in(w, w.chosen[:k]) for w, k in zip(data.wells, images, strict=True)]
        return judged(data, cells, images, [k is not None for k in stops])

    return Method(name, run, "comparator" if fixed else "candidate", primary="mean_error")


simulate: Callable[..., Acquired] = Acquired
SCENARIOS: dict[str, dict[str, Any]] = {
    "even": EVEN,
    "usual": {},
    "usual_raster": {"placement": "raster"},
    "usual_dispersed": {"placement": "dispersed"},
    "strong": STRONG,
    "mixed": {"mixed": True},
    "niche": NICHE,
    "wells_differ": {"well_sd": 0.3},
    "difference": EFFECT,
}
MODULE = Module(
    name="one_by_one",
    title="one field at a time: when to stop",
    simulate=simulate,
    points=points(SCENARIOS),
    methods=(
        *(_method(f"fixed_{k}", k) for k in FIXED),
        *(_method(name) for name in (*TOGETHER, *ALONE, "confidence_sequence")),
    ),
    rules=(),
)
