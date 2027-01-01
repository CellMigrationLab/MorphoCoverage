"""P11, the separation score: what it reads when nothing differs (docs/common/validation.md,
module P11).

The score is descriptive, with no p (owner, 2026-10-05): the share of a cell's nearest neighbours
that have its condition, against chance (``separation.separation``). It is read as ``lift``, 0 at
chance and 1 when perfect. Data: ``embedding`` on ``design``.

Outputs: ``lift`` and ``share`` by condition, ``chance``, ``repeat_lift`` (by repeat),
``repeats_first`` (the report says that the repeats separate more than the conditions) and
``notable`` (the lift is at least ``NOTABLE``, the report's limit for the repeats).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from morphocoverage.separation import NOTABLE, lift, separation

from .design import design_from
from .embedding import EmbeddingData, embedding_from, generate
from .runner import Method, Module, Point


def simulate(params: dict[str, Any], rng: np.random.Generator) -> EmbeddingData:
    """One data set (see the module)."""
    return generate(design_from(params), embedding_from(params), rng)


def as_reported(data: EmbeddingData, context: dict[str, Any]) -> dict[str, float]:
    """The scores of the space."""
    found = separation(
        data.objects,
        data.fovs,
        spaces={"table": list(data.columns)},
        observation_unit="cell",
        random_state=int(context["rng"].integers(2**31)),
    )
    row = found.spaces.iloc[0]
    by_condition = lift(row["share"], row["chance"])
    return {
        "lift": by_condition,
        "share": float(row["share"]),
        "chance": float(row["chance"]),
        "notable": float(by_condition >= NOTABLE),
        "repeat_lift": lift(row["repeat_share"], row["repeat_chance"]),
        "repeats_first": float(found.repeats_first("table")),
    }


METHODS = (Method("as_reported", as_reported, role="ours", primary="lift", intervals=False),)
BASE: dict[str, Any] = {"dims": 32, "batch": "additive", "batch_size": 1.0, "repeats": 4}
CHANGES: dict[str, dict[str, Any]] = {
    "centre": {},
    "n3": {"repeats": 3},
    "n6": {"repeats": 6},
    "nothing_differs": {"icc_well": 0.0, "icc_field": 0.0},
    "fields_only": {"icc_well": 0.0},
    "wells_15": {"icc_well": 0.15},
    "two_wells": {"wells": 2, "fields": 8},
    "two_wells_15": {"wells": 2, "fields": 8, "icc_well": 0.15},
    "few_fields": {"fields": 5},
    "384_columns": {"dims": 384},
    "low_rank": {"dims": 128, "rank": 5},
    "uneven": {"field_imbalance": 0.8, "cell_dispersion": 1.5},
}


def points() -> tuple[Point, ...]:
    """Without a difference, every design; with one, 0.3 to 1.5 within-group SD at two."""
    out = [Point(f"same_{n}", "stress", {**BASE, **c}) for n, c in CHANGES.items()]
    out += [
        Point(f"shift{s:g}_{name}", "screening", {**BASE, **CHANGES[name], "shift": s}, False, name)
        for name in ("centre", "wells_15")
        for s in (0.3, 0.6, 1.0, 1.5)
    ]
    return tuple(out)


MODULE = Module(
    name="p11",
    title="the separation score",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    shows=("lift", "lift_p90", "share", "chance", "notable", "repeat_lift", "repeats_first"),
)
