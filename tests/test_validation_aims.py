"""The benchmark's aims at a tiny size: P4's truth is that of every well the sample could have
had, and P1's module on the fewest values lifts the shipped limits. No result is computed here."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "simulations"))

from decisions.design import Design
from decisions.scalar import Scalar, generate
from decisions.sequential import sequence


def test_the_truth_of_a_sequence_does_not_depend_on_the_wells_that_were_imaged():
    """P4 asks for the mean over the wells the sample could have had (owner, 2026-10-13): with
    well effects alone it is one number, the mean of very many wells' own means."""
    spec = Scalar(icc_repeat=0.0, icc_well=0.4, icc_field=0.0, distribution="lognormal")
    few = Design(repeats=1, conditions=("control",), wells=2, fields=2)
    truths = {sequence(few, spec, np.random.default_rng(i)).truth for i in range(5)}
    assert max(truths) == pytest.approx(min(truths))
    many = generate(
        Design(repeats=1, conditions=("control",), wells=4000, fields=1, cells=1.0),
        spec,
        np.random.default_rng(0),
    ).conditional
    assert many["cell"].std() > 5
    assert many["cell"].mean() == pytest.approx(truths.pop(), rel=0.01)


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
