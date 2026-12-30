"""Mode A: one field at a time, and when to stop (PROTOCOL.md).

The rules are the package's own, replayed field by field as in a live session
(``morphocoverage.sequential``), none allowed to say "enough" before ``LEAST`` fields. A rule made
of several strategies stops when all of them say so after the same field.

The same wells are imaged in several orders (``ORDERS``), so a rule is compared with a fixed number
of fields in the same order, and an order with another on the same wells.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from decisions.candidates.sequential_rules import confidence_sequence
from decisions.runner import Method, Module
from decisions.tissue import Imaged, _placed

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
    WIDER,
    Experiment,
    cells_in,
    equal_shares,
    judged,
    places,
    points,
)

FIXED = tuple(range(5, FIELDS + 1, 5))
MARKER = 5.0  # the second feature: a stain of the rare cells, in SD, read by the novelty rule
DRAWS = 100  # of the two rules that resample
TARGET = RareTarget(
    detection_probability=0.95, min_fov_occurrences=1, phenotype="rare", fov_incidence=0.1
)


def _bootstrap(tolerance: float) -> SamplingStrategy:
    """The bootstrap of whole fields, its 95% half-width at ``tolerance``."""
    return FOVBootstrapStrategy(
        "centroid", tolerance / 1.96, None, DRAWS, 0, LEAST, features=("size",)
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
    "field_bootstrap": _bootstrap(TOLERANCE),
    "field_bootstrap_0.2": _bootstrap(WIDER),
    "plateau": DescriptorPlateauStrategy("size", TOLERANCE, 5, "order"),
    "spread": DescriptorSpreadStrategy("size", TOLERANCE, "fov", DRAWS, 0),
    "novelty": SupportNoveltyStrategy(
        _NEW.epsilon, 0.25, _NEW.min_other_fovs, _NEW.transform, _NEW.min_fovs,
        _NEW.min_novel_observations,
    ),
}  # fmt: skip
SEQUENCES = {"confidence_sequence": TOLERANCE, "confidence_sequence_0.2": WIDER}
_LIVE = (*TOGETHER, "field_bootstrap", "field_bootstrap_0.2", *SEQUENCES)
ORDERS: dict[str, tuple[str, ...]] = {  # and the rules replayed in each
    "random": (*TOGETHER, *ALONE, *SEQUENCES),
    "side_by_side": (),
    "spread": _LIVE,
    "blocks": _LIVE,
}


def in_blocks(well: Imaged, rng: np.random.Generator) -> np.ndarray:
    """One field at random in each of 64 equal blocks, in an order that visits both halves of
    the well, then its four quarters, and so on."""
    turned = np.array([int(f"{i:06b}"[::-1], 2) for i in range(64)]) ^ rng.integers(64)
    return equal_shares(places(well), 64, rng)[turned][:FIELDS]


class Acquired(Experiment):
    """An experiment imaged field by field, and where every rule stops in each well."""

    def __init__(self, params: dict[str, Any], rng: np.random.Generator) -> None:
        super().__init__(params, rng)
        self._noise, choice = rng.spawn(2)
        self.ordered: dict[str, list[Imaged]] = {"random": self.wells}
        for order, placement in (("side_by_side", "raster"), ("spread", "dispersed")):
            self.ordered[order] = [
                replace(w, chosen=_placed(replace(w.spec, placement=placement), choice))
                for w in self.wells
            ]
        self.ordered["blocks"] = [replace(w, chosen=in_blocks(w, choice)) for w in self.wells]

    def _tables(self, wells: list[Imaged]) -> tuple[pd.DataFrame, pd.DataFrame]:
        objects, fovs = [], []
        for number, well in enumerate(wells):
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
    def stops(self) -> dict[str, dict[str, list[int | None]]]:
        """Per order and rule, the field after which it stops in each well (``None``: never)."""
        return {order: self._stops(order) for order, rules in ORDERS.items() if rules}

    def _stops(self, order: str) -> dict[str, list[int | None]]:
        objects, fovs = self._tables(self.ordered[order])
        alone = {name: rule for name, rule in ALONE.items() if name in ORDERS[order]}
        steps: dict[tuple[str, int], set[int]] = {}
        together = {s.config_id: s for rules in TOGETHER.values() for s in rules}
        for rules, only in ((list(together.values()), None), (list(alone.values()), "rule")):
            for found in _evaluate_prefixes(
                objects, fovs, strategies=rules, feature_cols=["size", "marker"],
                acquisition_order_col="order", objective=ObjectiveConfig("balanced", rare=TARGET),
                fov_col="position_id", group_cols=["well"], min_fovs=LEAST, incremental=False,
                observation_unit="cell", n_jobs=1, stops_only=only,
            ):  # fmt: skip
                if found.result.rule_decision == "stop":
                    key = (found.result.config_id, int(found.result.group["well"]))
                    steps.setdefault(key, set()).add(found.step)
        named = {**TOGETHER, **{name: (rule,) for name, rule in alone.items()}}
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
        for name, tolerance in SEQUENCES.items():
            stops[name] = [_always_valid(w, tolerance) for w in self.ordered[order]]
        return stops


def _always_valid(well: Imaged, tolerance: float) -> int | None:
    """The first field after which the confidence sequence is within ``tolerance``."""
    values = well.field_values()
    for k in range(LEAST, FIELDS + 1):
        mean, low, _ = confidence_sequence(values[:k])
        if mean - low <= tolerance:
            return k
    return None


def _method(order: str, name: str, fixed: int | None = None) -> Method:
    def run(data: Acquired, context: dict[str, Any]) -> dict[str, float]:
        stops = [fixed] * len(data.wells) if fixed else data.stops[order][name]
        images = [k or FIELDS for k in stops]
        cells = [
            cells_in(w, w.chosen[:k]) for w, k in zip(data.ordered[order], images, strict=True)
        ]
        return judged(data, cells, images, [k is not None for k in stops])

    return Method(
        f"{order}:{name}", run, "comparator" if fixed else "candidate", primary="mean_error"
    )


simulate: Callable[..., Acquired] = Acquired
SCENARIOS: dict[str, dict[str, Any]] = {
    "even": EVEN,
    "usual": {},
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
        *(_method(order, f"fixed_{k}", k) for order in ORDERS for k in FIXED),
        *(_method(order, name) for order, rules in ORDERS.items() for name in rules),
    ),
    rules=(),
)
