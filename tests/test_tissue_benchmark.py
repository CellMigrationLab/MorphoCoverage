"""The benchmark's tissue with known truth and the intervals of a rare share
(data/simulations/decisions/tissue.py, candidates/share_intervals.py)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from morphocoverage import ObjectiveConfig, SamplingObjective
from morphocoverage.sequential import evaluate_acquisition_prefixes
from morphocoverage.strategies.scalar_precision import ScalarPrecisionStrategy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "simulations"))

from decisions import p4_tissue, scout
from decisions.candidates import share_intervals as intervals
from decisions.tissue import STRUCTURES, Tissue, acquire, chance_map


@pytest.mark.parametrize("structure", STRUCTURES)
def test_every_structure_has_the_same_average_share_and_the_truth_is_that_of_all_cells(structure):
    spec = Tissue(structure=structure, prevalence=0.03, cells=100.0)
    assert chance_map(spec, np.random.default_rng(0)).mean() == pytest.approx(0.03, abs=1e-6)
    data = acquire(spec, np.random.default_rng(0))
    assert data.truth["prevalence"] == data.labels.mean() == pytest.approx(0.03, abs=0.004)


def test_a_niche_holds_every_labelled_cell_in_few_fields():
    spread = acquire(Tissue(structure="uniform", prevalence=0.02), np.random.default_rng(1))
    niche = acquire(Tissue(structure="niche", prevalence=0.02), np.random.default_rng(1))
    assert niche.truth["occupancy"] < 0.12
    assert spread.truth["occupancy"] > 0.4


def test_the_size_of_a_field_and_its_place_are_separate_choices():
    def imaged(**change):
        return acquire(Tissue(fields=16, **change), np.random.default_rng(2))

    large, small, raster = imaged(), imaged(field_side=0.5), imaged(placement="raster")
    assert large.truth["prevalence"] == small.truth["prevalence"] == raster.truth["prevalence"]
    assert small.counts[1].mean() == pytest.approx(large.counts[1].mean() / 4, rel=0.25)
    assert (np.diff(raster.chosen) % 24**2 == 1).all()
    assert len(set(large.chosen)) == 16


def test_neighbouring_fields_resemble_each_other_only_when_the_tissue_is_patchy():
    def neighbours(length_share):
        data = acquire(
            Tissue(feature_share=length_share, fields=500, placement="raster"),
            np.random.default_rng(3),
        )
        means = np.array([v.mean() for v in data.field_values()])
        return np.corrcoef(means[:-1], means[1:])[0, 1]

    assert neighbours(0.3) > 0.7 and abs(neighbours(0.0)) < 0.15


def test_wrong_labels_change_what_is_recorded_and_not_the_truth():
    data = acquire(Tissue(prevalence=0.01, specificity=0.99), np.random.default_rng(4))
    assert data.recorded.mean() == pytest.approx(0.0199, abs=0.004)
    assert data.truth["prevalence"] == pytest.approx(0.01, abs=0.003)


@pytest.mark.parametrize(
    "wrong",
    [{"structure": "stripes"}, {"fields": 600}, {"structure": "niche", "prevalence": 0.2}],
)
def test_a_tissue_that_cannot_exist_is_refused(wrong):
    with pytest.raises(ValueError):
        Tissue(**wrong)


def test_the_binomial_intervals_are_those_of_scipy():
    for k, n in ((0, 20), (3, 50), (20, 20)):
        exact = stats.binomtest(k, n)
        for ours, method in ((intervals.clopper_pearson, "exact"), (intervals.wilson, "wilson")):
            found = exact.proportion_ci(method=method)
            assert ours(k, n)[1:] == pytest.approx((found.low, found.high), abs=1e-12)


def _by_field():
    return {
        "ratio_t": intervals.ratio_t,
        "logit_t": intervals.logit_t,
        "effective_size": intervals.effective_size,
        "beta_binomial": intervals.beta_binomial,
        "field_bootstrap": lambda p, n: intervals.field_bootstrap(
            p, n, np.random.default_rng(0), 500
        ),
    }


@pytest.mark.parametrize("name", list(_by_field()))
def test_labelled_cells_gathered_in_two_fields_say_less_than_the_same_cells_spread(name):
    cells = np.full(20, 50.0)
    spread, gathered = np.tile(np.arange(5.0), 4), np.r_[20.0, 20.0, np.zeros(18)]
    interval = _by_field()[name]
    (at, low, high), (at2, low2, high2) = interval(spread, cells), interval(gathered, cells)
    assert low <= at <= high and low2 <= at2 <= high2
    assert high2 - low2 > 1.5 * (high - low)
    assert intervals.wilson_cells(spread, cells) == intervals.wilson_cells(gathered, cells)


@pytest.mark.parametrize("name", list(_by_field()))
def test_no_labelled_cell_is_a_bound_from_the_fields_that_held_cells(name):
    cells = np.r_[np.full(20, 50.0), np.zeros(5)]
    found = _by_field()[name](np.zeros(25), cells)
    assert found == pytest.approx((0, 0, 1 - 0.025 ** (1 / 20)))
    assert found[2] > 10 * intervals.wilson_cells(np.zeros(25), cells)[2]


def test_known_error_rates_give_back_the_true_share():
    recorded = 0.9 * 0.02 + 0.01 * 0.98
    found = intervals.corrected((recorded, 0.0, 1.0), 0.9, 0.99)
    assert found == pytest.approx((0.02, 0.0, 1.0))
    assert np.isnan(intervals.corrected((0.1, 0.0, 1.0), 0.5, 0.5)[0])


def _overview(**change):
    params = {**scout.NICHE, "predictive": 0.9, **change}
    return scout.simulate(params, np.random.default_rng(5))


def test_a_field_chosen_twice_is_never_counted_and_every_policy_keeps_its_budget():
    seen = _overview()
    for policy in (
        scout.by_random,
        scout.by_distance,
        scout.by_strata,
        scout.by_score,
        scout.in_turn,
    ):
        assert len(set(policy(seen, np.random.default_rng(0)))) == scout.BUDGET, policy


def test_the_highest_scores_find_the_niche_and_overstate_its_share():
    chosen = {m.name: m.run(_overview(), {"rng": np.random.default_rng(1)}) for m in scout.METHODS}
    assert chosen["targeted"]["found_5"] == 1
    assert chosen["targeted"]["share_ratio"] > 5
    assert chosen["hybrid"]["random_part_ratio"] < chosen["hybrid"]["share_ratio"] / 2


def test_an_overview_that_does_not_show_the_phenotype_says_nothing_about_it():
    seen = _overview(predictive=0.0)
    assert abs(np.corrcoef(seen.score, seen.tissue.chance_per_field)[0, 1]) < 0.15


@pytest.mark.parametrize("tolerance", ["5", "2_5"])
def test_the_live_rules_of_the_stress_test_stop_where_the_packages_rules_do(tolerance):
    n = 60
    data = acquire(Tissue(fields=n, feature_share=0.02), np.random.default_rng(5))
    values = [np.maximum(v, -p4_tissue.MEAN) for v in data.field_values()]  # none negative
    same = SimpleNamespace(field_values=lambda: values, truth=data.truth)
    position = np.repeat(np.arange(n), [len(v) for v in values])
    cells = pd.DataFrame({"position_id": position, "area": np.concatenate(values)})
    cells["area"] += p4_tissue.MEAN
    target = float(tolerance.replace("_", ".")) / 100
    units = {"cell": "object", "field": "fov"}
    replay = evaluate_acquisition_prefixes(
        cells,
        fovs=pd.DataFrame({"position_id": np.arange(n), "order": np.arange(n)}),
        strategies=[ScalarPrecisionStrategy("area", target, u, "upper_95") for u in units.values()],
        feature_cols=["area"],
        acquisition_order_col="order",
        objective=ObjectiveConfig(SamplingObjective.POPULATION),
    )
    stops = {
        unit: {r.result.n_fovs for r in replay if f"_{u}" in r.result.strategy and
               r.result.decision == "stop"}
        for unit, u in units.items()
    }  # fmt: skip
    stops["both"] = stops["cell"] & stops["field"]
    for unit, fields in stops.items():
        name = "live_both" if unit == "both" else f"live_per_{unit}"
        found = p4_tissue.LIVE[f"{name}_{tolerance}"](same, {})
        assert found["stopped"] == 1 and found["fields"] == min(fields), unit
