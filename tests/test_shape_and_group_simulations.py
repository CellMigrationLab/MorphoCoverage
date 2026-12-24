"""The simulations behind two decisions (``data/simulations/shapes.py``, #615, and
``group_repeatability.py``, #397): their made-up tissues are what they claim, on small runs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

SIMULATIONS = Path(__file__).resolve().parents[1] / "data" / "simulations"


def _script(name: str):
    sys.path.insert(0, str(SIMULATIONS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(SIMULATIONS))


@pytest.mark.parametrize("shape", ["uniform", "poisson", "gamma", "bimodal", "pareto"])
def test_the_fields_change_the_organisation_and_never_the_distribution(shape):
    shapes = _script("shapes")
    known = shapes.truth(shape)
    rng = np.random.default_rng(0)
    for fields in shapes.FIELDS:
        cells = [shapes.sample(shape, fields, rng)[1] for _ in range(40)]
        values = np.concatenate(cells)
        assert values.mean() == pytest.approx(0, abs=0.1)
        # A Poisson's quantile jumps from one whole number to the next.
        if shape != "poisson":
            found = np.quantile(values, shapes.QUANTILES)
            np.testing.assert_allclose(found, known["quantiles"], atol=0.15)
        assert (values > shapes.TAIL).mean() == pytest.approx(known["tail"], abs=0.006)


def test_cells_of_one_field_are_alike_only_where_the_scenario_says_so():
    shapes = _script("shapes")
    rng = np.random.default_rng(1)
    spread = {}
    for fields in ("independent", "fields differ"):
        field, values = shapes.sample("normal", fields, rng)
        means = np.bincount(field, values) / np.bincount(field)
        spread[fields] = means.std() / (1 / np.sqrt(shapes.CELLS))
    assert spread["independent"] < 1.5
    assert spread["fields differ"] > 2


def test_a_group_that_is_only_a_staining_comes_back_in_the_other_fields():
    """Why coming back is not shown as evidence that a group is real."""
    groups = _script("group_repeatability")
    _, real = groups.replicate(("three states", 5, 0))
    assert real and all(g["real"] == 1 and g["recurs"] >= groups.SAME for g in real)
    _, stained = groups.replicate(("two stainings", 10, 0))
    assert stained and all(g["real"] == 0 and g["recurs"] >= groups.SAME for g in stained)
