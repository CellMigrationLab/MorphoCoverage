"""The benchmark's aims at a tiny size: P4 tells the wells imaged from the wells the sample could
have had, and P1's module on the fewest values lifts the shipped limits. No result is computed
here."""

from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "simulations"))

from decisions.design import Design
from decisions.scalar import Scalar, generate
from decisions.sequential import sequence


def test_a_sequence_has_a_truth_for_its_wells_and_one_for_the_sample():
    """With well effects alone the sample's mean is one number, the mean of very many wells' own
    means, whichever wells were imaged; the mean of the wells imaged changes with them."""
    spec = Scalar(icc_repeat=0.0, icc_well=0.4, icc_field=0.0, distribution="lognormal")
    few = Design(repeats=1, conditions=("control",), wells=2, fields=2)
    found = [sequence(few, spec, np.random.default_rng(i)) for i in range(5)]
    truths = {data.truth_sample for data in found}
    assert max(truths) == pytest.approx(min(truths))
    many = generate(
        Design(repeats=1, conditions=("control",), wells=4000, fields=1, cells=1.0),
        spec,
        np.random.default_rng(0),
    ).conditional
    assert many["cell"].std() > 5
    assert many["cell"].mean() == pytest.approx(truths.pop(), rel=0.01)
    assert np.std([data.truth for data in found]) > 3


def test_p4_judges_the_wells_imaged_and_reports_the_sample():
    """A stop right for its wells is not false, however far those wells are from the sample."""
    p4 = importlib.import_module("decisions.p4_sequential")
    run = next(m.run for m in p4.METHODS if m.name == "cluster_se")
    data = p4.simulate({**p4.CENTRE, "wells": 1}, np.random.default_rng(0))
    context = {"rng": np.random.default_rng(0), "smoke": True, "alpha": 0.05, "replicate": 0}
    at_stop = float(np.concatenate(data.field_values(int(run(data, context)["fields"]))).mean())
    for own, sample, expected in ((1, 1, (0, 0, 0)), (1, 1.2, (0, 1, 1)), (1.2, 1, (1, 0, 1))):
        moved = replace(data, truth=at_stop * own, truth_sample=at_stop * sample)
        found = run(moved, context)
        assert (found["false_stop"], found["false_stop_sample"], found["wells_miss"]) == expected
    wells = [p for p in p4.points() if p.name.startswith("wells_")]
    assert [p.params["wells"] for p in wells] == [1, 2, 3, 6]
    assert {p.kind for p in wells} == {"stress"}  # never gated
    assert {r.gate for r in p4.MODULE.rules} == {"false_stop"}


def test_the_few_value_module_lifts_the_limits_and_says_where_they_stand():
    module = importlib.import_module("decisions.p1_few_values")
    context = {"smoke": True, "rng": np.random.default_rng(1)}
    three = {"r1": np.array([5.0, 6.0, 7.0])}, {"r1": np.array([1.0, 2.0, 1.5])}
    found = module.shipped(three, context)
    assert found["allowed"] == 0 and found["no_test"] == 0 and found["p"] < 1
    ten = tuple({"r1": np.arange(10.0) + 1 + shift} for shift in (0, 1))
    assert module.shipped(ten, context)["allowed"] == 1
    params = {**module.VALUES, "repeats": 3, "cells": 5.0, "uneven": True}
    sides = module.simulate(params, np.random.default_rng(2))
    assert {len(x) for side in sides for x in side.values()} - {5}
