"""P10, unusual cells and new kinds: how many are marked when nothing is unusual?
(docs/common/validation.md, module P10).

Two methods, on the same data (``scalar`` on ``design``: correlated features, a control and one
condition):

- ``unusual``: the report's unusual cells (``workflows._shared_parts.unusual_result``: each value
  relative to the control of its repeat, the limit set so that 1% of the control's cells pass).
  Outputs: ``control_share`` and ``share`` (of the condition's cells marked), ``twice`` (the
  condition holds at least twice
  the control's share) and, with a planted state, ``found`` (the share of
  its cells marked) and ``right`` (the marked cells of the condition that are of the state);
- ``new_kinds``: the report's default definition of a new state (``default_novelty``), per well.
  Outputs: ``new_fields`` (the share of the fields that show one), ``any_new`` (any in the data
  set), ``said_rate`` (the rate the report gives for data without one,
  ``novelty_null``), ``not_listed``
  (the wells where that rate is above the report's limit, so it lists none) and, with a kind planted
  in one field of the condition, ``kind_found``.

``state`` is the share of the condition's cells moved up by ``moved`` SD on half of the features;
``kind`` the number of cells of one field moved so, together.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from morphocoverage import validate_input_tables
from morphocoverage.evaluator import iter_analysis_groups
from morphocoverage.metadata import CONDITION_COLUMN, REPEAT_COLUMN, REPEAT_GROUP_COLUMN
from morphocoverage.strategies.novelty_null import NOT_INFORMATIVE, null_rate
from morphocoverage.workflows._shared_parts import unusual_result
from morphocoverage.workflows.setup import Setup, default_novelty

from .design import CONTROL, FIELD_COLUMN, design_from
from .runner import Method, Module, Point
from .scalar import ScalarData, generate, scalar_from


@dataclass(frozen=True)
class Data:
    """The data set, and which cells were planted."""

    made: ScalarData
    planted: np.ndarray


def simulate(params: dict[str, Any], rng: np.random.Generator) -> Data:
    """One data set (see the module)."""
    spec = scalar_from(params)
    made = generate(design_from(params), spec, rng)
    for table in (made.objects, made.fovs):  # the repeats are the same ones in every condition
        table[REPEAT_GROUP_COLUMN] = table[REPEAT_COLUMN]
    objects = made.objects
    treated = (objects[CONDITION_COLUMN] != CONTROL).to_numpy()
    planted = np.zeros(len(objects), dtype=bool)
    if params.get("state"):
        planted = treated & (rng.random(len(objects)) < params["state"])
    if params.get("kind"):
        sizes = objects.loc[treated, FIELD_COLUMN].value_counts().sort_index()
        field = rng.choice(sizes.index[sizes >= params["kind"]].to_numpy())
        rows = np.flatnonzero((objects[FIELD_COLUMN] == field).to_numpy())
        planted[rng.choice(rows, size=params["kind"], replace=False)] = True
    if planted.any():
        columns = list(made.features[: max(1, len(made.features) // 2)])
        objects.loc[planted, columns] += params["moved"] * spec.cv * spec.level
    return Data(made, planted)


def unusual(data: Data, context: dict[str, Any]) -> dict[str, float]:
    """The unusual cells of the report (see the module)."""
    objects, fovs = data.made.objects, data.made.fovs
    columns = list(data.made.features)
    setup = Setup(
        columns[0],
        features=tuple(columns),
        control={CONDITION_COLUMN: CONTROL},
        observation_unit="cell",
        random_state=int(context["rng"].integers(2**31)),
        n_jobs=1,
    )
    marked = unusual_result(objects, fovs, setup, None, False, columns)[0].labels
    marked = marked.eq(True).fillna(False).to_numpy(dtype=bool)
    treated = (objects[CONDITION_COLUMN] != CONTROL).to_numpy()
    share, control = marked[treated].mean(), marked[~treated].mean()
    out = {"share": share, "control_share": control, "twice": float(share >= 2 * control > 0)}
    if data.planted.any():
        out["found"] = marked[data.planted].mean()
        out["right"] = (marked & data.planted).sum() / max(1, (marked & treated).sum())
    return {k: float(v) for k, v in out.items()}


@lru_cache(maxsize=4096)
def _said(counts: tuple[int, ...], columns: tuple[str, ...]) -> float:
    rate = null_rate(default_novelty(columns), counts, columns)
    return np.nan if rate is None else rate


def new_kinds(data: Data, context: dict[str, Any]) -> dict[str, float]:
    """The new states of the report's default definition, well by well (see the module)."""
    objects, fovs = data.made.objects, data.made.fovs
    columns = tuple(data.made.features)
    novelty = default_novelty(columns)
    table = validate_input_tables(objects, fovs=fovs, feature_cols=list(columns))
    kind_field = (
        set(objects.loc[data.planted, FIELD_COLUMN]) if context["params"].get("kind") else ()
    )
    fields = new = 0
    said, listed, kind_found = [], [], 0.0
    for _, well in iter_analysis_groups(table):
        flags = novelty.novel_observation_flags(well, new_states_only=True)
        if flags is None:
            continue
        found = set(well.objects.loc[flags, FIELD_COLUMN])
        fields, new = fields + len(well.fovs), new + len(found)
        kind_found = max(kind_found, float(bool(found & set(kind_field))))
        counts = well.objects[FIELD_COLUMN].value_counts()
        said.append(_said(tuple(sorted(int(c) for c in counts)), columns))
        listed.append(said[-1] > NOT_INFORMATIVE)
    out = {
        "new_fields": new / fields if fields else np.nan,
        "any_new": float(new > 0),
        "said_rate": float(np.nanmean(said)) if said else np.nan,
        "not_listed": float(np.mean(listed)) if listed else np.nan,
    }
    return {**out, "kind_found": kind_found} if kind_field else out


METHODS = (
    Method("unusual", unusual, "ours", "unusual", primary="share", intervals=False),
    Method("new_kinds", new_kinds, "ours", "new", primary="new_fields", intervals=False),
)
BASE: dict[str, Any] = {"distribution": "lognormal", "features": 6, "correlation": 0.5}
CHANGES: dict[str, dict[str, Any]] = {
    "centre_n3": {"repeats": 3},
    "centre_n4": {},
    "centre_n6": {"repeats": 6},
    "wells_differ": {"icc_well": 0.15},
    "fields_differ": {"icc_field": 0.3},
    "heavy_tails": {"distribution": "t3"},
    "very_skewed": {"cv": 0.8},
    "15_features": {"features": 15},
    "5_fields": {"fields": 5},
    "mean_moves_0.5": {"effect": 0.5},
    "mean_moves_1": {"effect": 1.0},
}
PLANTED: dict[str, dict[str, Any]] = {
    "state_2pct_2sd": {"state": 0.02, "moved": 2.0},
    "state_2pct_4sd": {"state": 0.02, "moved": 4.0},
    "kind_5_cells_5sd": {"kind": 5, "moved": 5.0},
    "kind_12_cells_5sd": {"kind": 12, "moved": 5.0},
}


def points() -> tuple[Point, ...]:
    """Nothing unusual in every design; then a state and a new kind, at 4 repeats."""
    out = [Point(f"same_{n}", "stress", {**BASE, **c}) for n, c in CHANGES.items()]
    out += [Point(n, "stress", {**BASE, **c}, False, n.split("_")[0]) for n, c in PLANTED.items()]
    return tuple(out)


MODULE = Module(
    name="p10",
    title="unusual cells and new kinds",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    shows=(
        "control_share", "share", "twice", "found", "right",
        "new_fields", "any_new", "said_rate", "not_listed", "kind_found",
    ),
)  # fmt: skip
