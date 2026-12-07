"""Numerical cancellation is never a perfect separation, and a test the arithmetic cannot
resolve says so (ChatGPT review bo, blockers 1 and 2; ``sampling_unit._null_counts``).

The fast centred sums of the cell-level and field-level tests cancel the spread of a nearly
perfect separation: sides ``[0, e]`` and ``[1, 1 + e]`` (e = 2**-28) give a pooled variance
of exactly 0 there while ``cohen_d`` is finite. The observed labelling is therefore also
computed directly (two passes), and when the two disagree every labelling is scored
directly. When even the direct |d| and ``cohen_d`` disagree on whether the sides vary (a
spread at the zero-spread threshold), the test is *unresolved*: d kept, p NaN, its own
status, never "no spread" and never p = 1, counted in the correction as a test that rejects
nothing.
"""

from __future__ import annotations

import copy
from fractions import Fraction
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import _discovery_tests, feature_ranking
from morphocoverage.sampling_unit._cell_sums import CentredSums
from morphocoverage.sampling_unit._discovery_gate import _gated
from morphocoverage.sampling_unit._null_counts import UNRESOLVED, for_correction
from morphocoverage.sampling_unit._units import permutation_p, randomization_test
from morphocoverage.sampling_unit.contrast_cells import cell_table, cell_test, trusted_test
from morphocoverage.statistics import benjamini_hochberg, cohen_d

E28, E29 = 2.0**-28, 2.0**-29
# Six and six values at a level of 1e6 whose pooled SD is at the zero-spread threshold
# (1e-12 of their mean absolute value): cohen_d reads a spread (d 0.373), the direct
# two-pass computation on the centred values reads none, by 5e-10 of the threshold.
AT_THRESHOLD = (
    [
        "0x1.e848000002a51p+19",
        "0x1.e847fffffe004p+19",
        "0x1.e84800000326ap+19",
        "0x1.e847fffffe84ap+19",
        "0x1.e847ffffffe39p+19",
        "0x1.e848000003d3ep+19",
    ],
    [
        "0x1.e847fffffe314p+19",
        "0x1.e84800000228ap+19",
        "0x1.e848000000ff7p+19",
        "0x1.e848000000197p+19",
        "0x1.e847fffffe993p+19",
        "0x1.e8480000014a6p+19",
    ],
)


def _at_threshold() -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.array([float.fromhex(x) for x in side]) for side in AT_THRESHOLD)


def _fields(values: np.ndarray) -> list:
    """One unit, one field a value."""
    return [[np.array([v]) for v in values]]


def _exact_p(treated: np.ndarray, control: np.ndarray) -> float:
    """The exact randomization p of |d| over every labelling (no spread on any labelling)."""
    values = [Fraction(float(v)) for v in [*treated, *control]]
    n = len(treated)

    def d2(chosen: tuple[int, ...]) -> Fraction:
        a = [values[i] for i in chosen]
        b = [values[i] for i in range(len(values)) if i not in chosen]
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        within = sum((x - ma) ** 2 for x in a) + sum((x - mb) ** 2 for x in b)
        return (ma - mb) ** 2 / within

    observed = d2(tuple(range(n)))
    every = [d2(c) for c in combinations(range(len(values)), n)]
    return sum(d >= observed for d in every) / len(every)


def test_the_review_counterexample_is_not_an_infinite_d():
    treated, control = np.array([0.0, E28]), np.array([1.0, 1.0 + E28])
    sums = CentredSums.of(treated, control)
    # The fast sums cancel the spread (the defect); the direct computation keeps it.
    assert np.isinf(sums.separations(np.arange(2)[None, :], True)[0])
    direct = sums.direct(np.arange(2)[None, :], np.arange(2, 4)[None, :])[0]
    assert np.isfinite(direct)
    assert direct == pytest.approx(abs(cohen_d(treated, control)), rel=1e-12)
    test = cell_test(treated, control, 999, np.random.default_rng(0))
    assert not test.unresolved and np.isfinite(test.d)


def test_a_cancelled_observed_spread_gives_the_exact_p():
    # Three and three: the fast sums read the observed sides as a perfect separation, so
    # only perfect separations counted (p about 0.05); the exact p is 2 of 20 labellings.
    treated, control = np.array([2 * E29, 3 * E29, 0.0]), np.array([1, 1 + E29, 1 + 2 * E29])
    assert _exact_p(treated, control) == pytest.approx(0.1)
    p = cell_test(treated, control, 9999, np.random.default_rng(0)).p
    assert p == pytest.approx(0.1, abs=0.015)
    assert permutation_p(
        _fields(treated), _fields(control), False, 999, np.random.default_rng(0)
    ) == pytest.approx(0.1)


@pytest.mark.parametrize("seed", range(4))
def test_near_separations_at_offsets_match_the_exact_p(seed):
    """Unequal sides, offsets and near-constant values, where the shuffles cancel too."""
    rng = np.random.default_rng(seed)
    level = (0.0, 1.0, 1e3, 1e6)[seed]
    e = 2.0**-24 * max(level, 1.0) * rng.uniform(0.5, 1)
    treated = level + rng.integers(0, 4, 3) * e
    control = level + 1e-3 * max(level, 1.0) + rng.integers(0, 4, 4) * e
    if not np.isfinite(cohen_d(treated, control)):
        pytest.skip("no spread in this draw")
    expected = _exact_p(treated, control)
    assert cell_test(treated, control, 9999, np.random.default_rng(1)).p == pytest.approx(
        expected, abs=0.02
    )
    field = permutation_p(_fields(treated), _fields(control), False, 999, np.random.default_rng(1))
    assert field == pytest.approx(max(expected, 1 / 35))


def test_a_spread_at_the_threshold_is_unresolved_not_flat():
    treated, control = _at_threshold()
    assert np.isfinite(cohen_d(treated, control))
    test = cell_test(treated, control, 99, np.random.default_rng(0))
    assert test.unresolved and np.isnan(test.p) and test.d == cohen_d(treated, control)
    # The field-level test: no p (never the flat feature's 1), its own status.
    row = randomization_test(
        _fields(treated), _fields(control), None, 999, np.random.default_rng(0), True
    )
    assert row["status"] == UNRESOLVED and np.isnan(row["p_value"])
    assert np.isfinite(row["d_fields"])
    assert np.isnan(permutation_p(_fields(treated), _fields(control), False, 999, None))


def test_an_unresolved_test_draws_what_a_resolved_one_draws():
    """The shuffles' keys are drawn either way, so the generator ends where ``_tests``
    skips it to (``n_permutations`` times the observations)."""
    treated, control = _at_threshold()
    rng = np.random.default_rng(3)
    skipped = copy.deepcopy(rng)
    cell_test(treated, control, 250, rng)
    skipped.bit_generator.advance(250 * 12)
    assert rng.random() == skipped.random()


def test_the_cell_table_marks_the_unresolved_test_and_leaves_it_in_the_family():
    treated, control = _at_threshold()
    ordinary = np.random.default_rng(5)
    pooled = {
        "a": {
            "treated_by_repeat": {"r1": treated},
            "control_by_repeat": {"r1": control},
            "control_all": {"r1": control},
            "control_condition": "ctrl",
        },
        "b": {
            "treated_by_repeat": {"r1": 1e6 + ordinary.normal(0.3, 1, 30)},
            "control_by_repeat": {"r1": 1e6 + ordinary.normal(0, 1, 30)},
            "control_all": {"r1": 1e6 + ordinary.normal(0, 1, 30)},
            "control_condition": "ctrl",
        },
    }
    table = cell_table(pooled, pd.DataFrame(), 99, lambda *key: np.random.default_rng(0))
    a, b = table.iloc[0], table.iloc[1]
    assert a["unresolved"] == ["p_cells"] and b["unresolved"] == []
    assert np.isfinite(a["d_cells"]) and np.isnan(a["p_cells"]) and np.isnan(a["q_cells"])
    # b's q is corrected over two tests, a's counted as a p of 1.
    assert b["q_cells"] == pytest.approx(benjamini_hochberg(np.array([1.0, b["p_cells"]]))[1])
    trusted = trusted_test(
        {"r1": treated}, {"r1": control}, {"r1": control}, 99, np.random.default_rng(0)
    )
    # Normalised, these values have no spread at all (cohen_d NaN): a flat test, resolved.
    assert not trusted["unresolved"] and trusted["normalised"]


def test_discovery_says_unresolved_not_no_spread(monkeypatch):
    def unresolved(*args, **kwargs):
        return {
            "d": 0.37,
            "p": np.nan,
            "normalised": False,
            "balanced": False,
            "unresolved": True,
            "observations": 6,
            "control_observations": 6,
            "retest": [],
            "permutations": 99,
        }

    monkeypatch.setattr(_discovery_tests, "trusted_test", unresolved)
    treated, control = _at_threshold()
    side = {
        "by_t": {"r1": treated},
        "by_c": {"r1": control},
        "every": {"r1": control},
        "control_condition": "ctrl",
        "log": False,
    }
    row, retest = _discovery_tests._row("x", "drug", side, 99, np.random.default_rng(0), 0.05)
    assert row["status"] == UNRESOLVED != _discovery_tests.NO_SPREAD
    assert np.isnan(row["p_cells"]) and row["d"] == 0.37 and retest == []


def test_the_discovery_gate_keeps_an_unresolved_test_in_the_family():
    tests = pd.DataFrame(
        {
            "feature": ["x", "y"],
            "condition": ["drug", "drug"],
            "control_condition": ["ctrl", "ctrl"],
            "d": [0.37, 1.2],
            "p_cells": [np.nan, 0.03],
            "p_paired": [np.nan, np.nan],
            "p_paired_raw": [np.nan, np.nan],
            "paired_values": ["normalised", "normalised"],
            "repeats": [1, 1],
            "repeat_sd": [np.nan, np.nan],
            "permutations": [np.nan, 999],
            "status": [UNRESOLVED, "ok"],
        }
    )
    gated = _gated(tests, {"drug": {"r1"}}, {}, None, 0, 0.05, 1)
    assert np.isnan(gated.loc[0, "q_cells"]) and not gated.loc[0, "passes"]
    assert gated.loc[1, "q_cells"] == pytest.approx(0.06)  # m = 2, not 1
    assert for_correction(np.array([np.nan, 0.03]), np.array([True, False]))[0] == 1.0


def test_feature_ranking_withholds_the_unresolved_p_and_q():
    treated, control = _at_threshold()
    rng = np.random.default_rng(9)
    rows = []
    for repeat in ("r1", "r2"):
        for condition, values in (("drug", treated), ("ctrl", control)):
            if repeat == "r2":
                values = 1e6 + rng.normal(0.5 if condition == "drug" else 0, 1, 6)
            for field, value in enumerate(values):
                rows.append(
                    {
                        "condition": condition,
                        "biological_repeat": repeat,
                        "repeat_group": repeat,
                        "position_id": f"{condition}-{repeat}-{field}",
                        "x": value,
                    }
                )
    objects = pd.DataFrame(rows)
    fovs = objects.drop(columns="x").drop_duplicates().reset_index(drop=True)
    tests = feature_ranking(
        objects,
        fovs,
        features=["x"],
        control={"condition": "ctrl"},
        fields_independent=True,
        n_permutations=499,
        observation_unit="cell",
        random_state=0,
    ).tests.set_index("biological_repeat")
    assert tests.loc["r1", "status"] == UNRESOLVED
    assert np.isnan(tests.loc["r1", "p_value"]) and np.isnan(tests.loc["r1", "q_value"])
    assert not tests.loc["r1", "passes_gate"]
    p2 = tests.loc["r2", "p_value"]
    assert tests.loc["r2", "q_value"] == pytest.approx(min(1.0, 2 * p2))
