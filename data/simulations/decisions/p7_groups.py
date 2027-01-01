"""P7, groups of cells: what "Are there distinct groups of cells?" says of the conditions
(docs/common/validation.md, module P7).

The groups are found on the cells of every condition pooled (``sampling_unit.find_populations``)
and each group's share is compared with the control's across the repeats
(``workflows._population_tests.enrichment_tests``), without a correction for the number of
groups, as the report does. Data: ``populations`` on ``design``, a control and one condition.

Outputs, per data set: ``groups`` (listed), ``tested``, ``differ`` (their shares with p at most
0.05), ``any_differ``, ``one_cloud``; with a planted group, ``planted_listed`` (a listed group
covers the same cells: Jaccard index of at least ``SAME``), ``planted_differs`` (that group has p
at most 0.05) and ``others_differ`` (listed groups with p at most 0.05 whose cells are not planted
ones, for less than a tenth). At the ``null`` points no share differs between the conditions, so
every one that "differs" is false.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from morphocoverage.sampling_unit import find_populations
from morphocoverage.workflows._population_tests import enrichment_tests

from .design import CONTROL, design_from
from .populations import PopulationData, generate, population_from
from .runner import Method, Module, Point

SAME = 0.5


def simulate(params: dict[str, Any], rng: np.random.Generator) -> PopulationData:
    """One data set (see the module)."""
    return generate(design_from(params), population_from(params), rng)


def as_reported(data: PopulationData, context: dict[str, Any]) -> dict[str, float]:
    """The groups listed and their shares compared, held against the planted group."""
    seed = int(context["rng"].integers(2**31))
    columns = list(data.embedding or data.features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # fallback: umap-learn's note on its seed, one per call
        found = find_populations(
            data.objects, data.fovs, features=columns, observation_unit="cell", random_state=seed
        )
    names = found.of_kind("group")
    marked = data.objects.assign(**{name: found.membership(name) for name in names})
    tests = enrichment_tests(marked, names, CONTROL)
    differ = tests.loc[tests["p_paired"] <= context["alpha"], "feature"]
    out = {
        "groups": float(len(names)),
        "tested": float(tests["p_paired"].notna().sum()),
        "differ": float(len(differ)),
        "any_differ": float(len(differ) > 0),
        "one_cloud": float(found.settings["one_cloud"]),
    }
    planted = np.asarray(data.truth["labels"], dtype=bool)
    if planted.any():
        held = {name: found.labels.eq(name).to_numpy() for name in names}
        same = [n for n, h in held.items() if (h & planted).sum() >= SAME * (h | planted).sum()]
        out["planted_listed"] = float(bool(same))
        out["planted_differs"] = float(bool(set(same) & set(differ)))
        out["others_differ"] = float(sum(planted[held[n]].mean() < 0.1 for n in differ))
    return out


METHODS = (Method("as_reported", as_reported, role="ours", primary="groups", intervals=False),)
BASE: dict[str, Any] = {"fields": 10, "features": 6}
STATES: dict[str, dict[str, Any]] = {
    "none": {"structure": "none"},
    "clear": {"structure": "clear", "prevalence": 0.2},
    "rare": {"structure": "rare", "prevalence": 0.03},
}


def points() -> tuple[Point, ...]:
    """Without a difference: no group, a clear and a rare one, by repeats, then a weak group, one
    of the first repeat only, an embedding, and no spread of the shares. With one: odds times 2
    and 4."""
    out = []
    for n in (3, 4, 6):
        for name, state in STATES.items():
            out.append(Point(f"same_{name}_n{n}", "screening", {**BASE, "repeats": n, **state}))
            for odds in (2.0, 4.0) if name != "none" else ():
                params = {**BASE, "repeats": n, **state, "enrichment": odds}
                name_ = f"odds{odds:g}_{name}_n{n}"
                out.append(Point(name_, "screening", params, False, "enriched"))
    for name, change in {
        "weak": {"structure": "weak"},
        "batch": {"structure": "batch"},
        "none_embedding": {"structure": "none", "embedding_dims": 64},
        "clear_embedding": {"structure": "clear", "embedding_dims": 64},
        "none_fields_differ": {"structure": "none", "icc_field": 0.3},
    }.items():
        out.append(Point(f"same_{name}_n4", "screening", {**BASE, "repeats": 4, **change}))
    return tuple(out)


MODULE = Module(
    name="p7",
    title="groups of cells, and their share by condition",
    simulate=simulate,
    points=points(),
    methods=METHODS,
    shows=(
        "groups", "one_cloud", "differ", "any_differ",
        "planted_listed", "planted_differs", "others_differ",
    ),
)  # fmt: skip
