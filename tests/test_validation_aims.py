"""The benchmark's aims at a tiny size: P1 and P5 read a dataset as the package does, P1's additions
shuffle what they say, P1's module on few values lifts the shipped limits and leaves small repeats
out, and P4 tells the wells imaged from the wells the sample could have had. No result is computed
here."""

from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "simulations"))

from decisions import p1_few_values, p1_repeat_inference, p1_shuffles, p5_multiple_testing
from decisions.design import Design
from decisions.scalar import Scalar, generate
from decisions.sequential import sequence

from morphocoverage import ObjectiveConfig, SamplingObjective
from morphocoverage.sampling_unit import feature_discovery
from morphocoverage.sampling_unit.contrast_cells import trusted_test
from morphocoverage.sequential import evaluate_acquisition_prefixes
from morphocoverage.statistics import paired_t
from morphocoverage.strategies import ScalarPrecisionStrategy

CONTEXT = {"smoke": True, "alpha": 0.05, "replicate": 0}


def _context(seed: int = 0) -> dict:
    return {**CONTEXT, "rng": np.random.default_rng(seed)}


@pytest.mark.parametrize(
    "outcome", [{}, {"distribution": "background"}, {"distribution": "zero_inflated", "level": 3}]
)
def test_p1_reads_a_dataset_as_the_feature_discovery_does(outcome):
    """The exploratory d, the paired p and the verdict of the package on the same tables, for a
    positive feature, one with negative values and a count with zeros."""
    params = {**p1_repeat_inference.CENTRE, "repeats": 4, "effect": 1.0, "fields": 4, **outcome}
    tables = generate(
        p1_repeat_inference.design_from(params),
        p1_repeat_inference.scalar_from(params),
        np.random.default_rng(3),
    )
    data = p1_repeat_inference.compared(params, np.random.default_rng(3))
    row = feature_discovery(
        tables.objects,
        tables.fovs.assign(repeat_group=tables.fovs["biological_repeat"]),
        features=["x0"],
        control={"condition": "control"},
        fov_col="position_id",
    ).tests.iloc[0]
    assert data.exploratory["normalised"] == row["normalised"] == (min(data.values) >= 0)
    # The median of 100 random draws when the repeats are unbalanced: the draws differ.
    assert data.exploratory["d"] == pytest.approx(row["d"], abs=0.1)
    assert p1_repeat_inference.paired(data, _context())["p"] == pytest.approx(row["p_paired"])
    both = p1_repeat_inference.reproducible(data, _context())["p"]
    assert (both <= 0.05) == row["confirmed"]


def test_p1_with_zeros_has_a_paired_test_on_ratios_beside_the_packages_differences():
    params = {**p1_repeat_inference.CENTRE, "distribution": "zero_inflated", "level": 3.0}
    data = p1_repeat_inference.compared(params, np.random.default_rng(0))
    plain, ratio = (
        f(data, _context()) for f in (p1_repeat_inference.paired, p1_repeat_inference.paired_ratio)
    )
    means = [np.array([x.mean() for x in side.values()]) for side in data.cells()]
    assert plain["p"] == pytest.approx(paired_t(means[0] - means[1]))
    assert ratio["p"] == pytest.approx(paired_t(np.log(means[0] / means[1])))


def test_shuffling_whole_fields_needs_a_difference_beyond_the_fields():
    """Two fields far apart, one a side: clear for the cells, nothing for the two fields."""
    rng = np.random.default_rng(0)
    side = {"R1": [rng.normal(10, 1, 50), rng.normal(20, 1, 50)]}
    other = {"R1": [rng.normal(13, 1, 50), rng.normal(23, 1, 50)]}
    data = p1_repeat_inference.Compared(side, other, {}, 0)
    found = {m.name: m.run(data, _context())["p"] for m in p1_shuffles.METHODS}
    assert found["cells_raw"] <= 0.05 and found["within_raw"] <= 0.05
    assert found["fields_raw"] > 0.3
    alone = p1_shuffles.cells(True)(data, _context())
    assert 0.05 < alone["stated"] < alone["stated_high"]  # one repeat: the page's range


def test_a_repeat_far_smaller_than_the_others_is_left_out_and_never_one_value_a_repeat():
    params = {**p1_few_values.VALUES, "repeats": 4, "cells": 200, "small": 2, "where": "repeat"}
    sides = p1_few_values.simulate(params, np.random.default_rng(1))
    assert [len(x) for x in sides[0].values()] == [2, 200, 200, 200]
    methods = {m.name: m.run for m in p1_few_values.METHODS}
    kept = tuple({r: x for r, x in side.items() if r != "R1"} for side in sides)
    assert methods["paired_t_left_out"](sides, _context()) == methods["paired_t"](kept, _context())
    assert methods["paired_t"](sides, _context())["p"] != methods["paired_t"](kept, _context())["p"]
    blots = tuple({r: x[:1] for r, x in side.items()} for side in sides)
    assert methods["paired_t_left_out"](blots, _context()) == methods["paired_t"](blots, _context())
    assert (
        methods["reproducible"](blots, _context())["p"]
        == methods["paired_t"](blots, _context())["p"]
    )


def test_p5_tests_the_cells_and_the_repeats_as_the_package_does():
    settings = {**p5_multiple_testing.DEFAULTS, "features": 6, "nonnull": 0.5, "effect": 0.1}
    y, nonnull = p5_multiple_testing.values(settings, np.random.default_rng(0))
    exploratory, across = p5_multiple_testing.tests(y)
    assert list(nonnull) == [True] * 3 + [False] * 3
    for j in range(6):
        t, c = ({r: y[side, r, :, j].astype(float) for r in range(4)} for side in (1, 0))
        found = trusted_test(t, c, c, 1999, np.random.default_rng(j))["p"]
        assert exploratory[0, j] == pytest.approx(found, abs=0.04)
        ratios = np.log([t[r].mean() / c[r].mean() for r in range(4)])
        assert across[0, j] == pytest.approx(paired_t(ratios), rel=1e-3)


def test_p5_counts_the_false_among_what_a_report_would_list():
    p = np.array([[0.01, 0.2, 0.01, 0.03]]), np.array([[0.01, 0.01, 0.2, 0.04]])
    data = p5_multiple_testing.Report(*p, np.array([True, True, False, False]))
    found = p5_multiple_testing.as_reported(data, _context())
    assert found["candidates"] == 3 and found["false_candidates"] == 2
    assert found["wrong_reproducible"] == 0.5 and found["found_reproducible"] == 0.5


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


def test_the_live_rule_of_p4_is_the_one_a_session_runs():
    """It stops at the field where the package's rule does."""
    p4 = importlib.import_module("decisions.p4_sequential")
    data = p4.simulate({**p4.CENTRE, "cells": 40.0}, np.random.default_rng(0))
    stop = next(m.run for m in p4.METHODS if m.role == "ours")(data, _context())
    rule = ScalarPrecisionStrategy("x0", 0.05, "fov", "upper_95")
    place = {name: i for i, name in enumerate(data.order)}
    replay = evaluate_acquisition_prefixes(
        data.objects[["position_id", "x0"]],
        fovs=pd.DataFrame({"position_id": data.order, "order": range(len(place))}),
        strategies=[rule],
        feature_cols=["x0"],
        acquisition_order_col="order",
        objective=ObjectiveConfig(SamplingObjective.POPULATION),
    )
    first = min(r.result.n_fovs for r in replay if r.result.decision == "stop")
    assert stop["stopped"] == 1 and stop["fields"] == max(first, p4.FIRST)


def test_the_few_value_module_lifts_the_limits_and_says_where_they_stand():
    module = importlib.import_module("decisions.p1_few_values")
    context = {"smoke": True, "rng": np.random.default_rng(1)}
    three = {"r1": np.array([5.0, 6.0, 7.0])}, {"r1": np.array([1.0, 2.0, 1.5])}
    found = module.shipped(three, context)
    assert found["allowed"] == 0 and found["not_run"] == 0 and found["p"] < 1
    ten = tuple({"r1": np.arange(10.0) + 1 + shift} for shift in (0, 1))
    assert module.shipped(ten, context)["allowed"] == 1
    params = {**module.VALUES, "repeats": 3, "cells": 5.0, "uneven": True}
    sides = module.simulate(params, np.random.default_rng(2))
    assert {len(x) for side in sides for x in side.values()} - {5}
