"""A direct analysis pairs a lean table through its own field identifier (#693).

A lean observation table leaves the condition to the FOV table. With a custom ``fov_col``,
``check_tables`` attaches the condition through it and accepts the tables; every direct analysis
that pairs the repeats must pair the same representation (``pair_by_repeat_group(...,
field=(fov_col, group_cols))``), not refuse it as a table without the condition. Each gives the
result of the same table with the condition written in it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from morphocoverage import check_tables
from morphocoverage.normalize import normalize_to_control, normalize_to_own
from morphocoverage.retrospective import RepresentationControl, representation_control
from morphocoverage.retrospective.effect_preservation import effect_preservation
from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.sampling_unit.discovery import feature_discovery
from morphocoverage.sampling_unit.distribution import distribution_contrast
from morphocoverage.sampling_unit.object_rules import object_rule_check
from morphocoverage.sampling_unit.ranking import feature_ranking
from morphocoverage.sampling_unit.unusual import unusual_objects
from morphocoverage.workflows._setup_parts import default_novelty

CONTROL = {"condition": "ctrl"}
# The folder rep1 is in G1 under ctrl and in G2 under drug: read without the condition, the
# repeats cannot be paired.
GROUPS = {
    ("ctrl", "rep1"): "G1",
    ("ctrl", "rep2"): "G2",
    ("drug", "rep1"): "G2",
    ("drug", "rep2"): "G1",
}


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The issue's reproduction: the FOV table names each field by ``well`` and holds the
    condition; the observation table holds the field and the repeat folder, not the condition."""
    rng = np.random.default_rng(0)
    fovs, rows = [], []
    for (condition, repeat), group in GROUPS.items():
        for field in range(3):
            well = f"{condition}-{repeat}-{field}"
            fovs.append(
                {
                    "well": well,
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": group,
                }
            )
            rows += [
                {"well": well, "biological_repeat": repeat, "x": rng.normal(5)} for _ in range(6)
            ]
    return pd.DataFrame(rows), pd.DataFrame(fovs)


ROUTES: dict[str, Callable[[pd.DataFrame, pd.DataFrame], Any]] = {
    "normalize_to_control": lambda o, f: normalize_to_control(
        o, f, feature_cols=["x"], control=CONTROL, fov_col="well"
    ),
    "normalize_to_own": lambda o, f: normalize_to_own(
        o, f, feature_cols=["x"], own={"ctrl": "ctrl", "drug": "ctrl"}, fov_col="well"
    ),
    "feature_ranking": lambda o, f: feature_ranking(
        o, f, features=["x"], control=CONTROL, n_permutations=50, fov_col="well"
    ),
    "feature_discovery": lambda o, f: feature_discovery(
        o, f, features=["x"], control=CONTROL, n_permutations=50, fov_col="well"
    ),
    "condition_contrast": lambda o, f: condition_contrast(
        o, f, feature="x", control=CONTROL, n_permutations=50, n_draws=10, fov_col="well"
    ),
    "distribution_contrast": lambda o, f: distribution_contrast(
        o, f, features=["x"], control=CONTROL, fov_col="well"
    ),
    "object_rule_check": lambda o, f: object_rule_check(
        o, f, feature="x", control=CONTROL, n_draws=50, fov_col="well"
    ),
    "unusual_objects": lambda o, f: unusual_objects(
        o, f, feature_cols=["x"], reference=CONTROL, fov_col="well"
    ),
    "effect_preservation": lambda o, f: effect_preservation(
        o, f, feature="x", control=CONTROL, n_draws=10, random_state=0, fov_col="well"
    ),
    "representation_control": lambda o, f: representation_control(
        o,
        f,
        feature_cols=["x"],
        novelty=default_novelty(["x"]),
        control=RepresentationControl(positive={"condition": "drug"}, reference=CONTROL),
        pair_cols=["biological_repeat"],
        fovs_seen=2,
        draws=2,
        fov_col="well",
    ),
}


def test_check_tables_accepts_the_lean_table() -> None:
    lean, fovs = _tables()
    check = check_tables(
        lean, fovs, feature_cols=["x"], fov_col="well", control=CONTROL, observation_unit="cell"
    )
    assert check.ok


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_lean_table_is_paired_as_the_full_one(route: str) -> None:
    lean, fovs = _tables()
    full = lean.merge(fovs[["well", "condition"]], on="well", validate="many_to_one")
    from_lean = ROUTES[route](lean, fovs)
    from_full = ROUTES[route](full, fovs)
    if isinstance(from_lean, pd.DataFrame):
        # A normalised table keeps the columns it was given: the lean one stays lean.
        assert "condition" not in from_lean.columns
        pd.testing.assert_frame_equal(from_lean, from_full[from_lean.columns])
    else:
        assert repr(from_lean) == repr(from_full)
