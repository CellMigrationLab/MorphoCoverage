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
import math
from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest
from _helpers_exact_p import exact_row

from morphocoverage.plots_pairwise import CELL_PANEL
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
            "too_few": False,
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
        "error": {},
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
            "change": [np.nan, np.nan],
            "paired_values": ["normalised", "normalised"],
            "repeats": [1, 1],
            "repeat_sd": [np.nan, np.nan],
            "fields_sd": [np.nan, np.nan],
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


# --- Numerical validity beyond the observed labelling (ChatGPT review bs, blocker 1) ---------


def _exact_field_p(treated: np.ndarray, control: np.ndarray) -> float:
    """The exact field-level p of one value a field, by ``_helpers_exact_p``'s rational reference:
    the package's rules applied exactly, the tie allowance included."""
    row = exact_row([Fraction(float(v)) for v in treated], [Fraction(float(v)) for v in control])
    return row["p_allowance"]


# The review's example: six singleton fields a side, values 1..6 and 7..12 times a level.
# Every assignment's sums of squares overflow at 1e200 (an infinite variance, d 0, p 1 before
# the fix); the exact p is 2/924, the observed assignment and its mirror.
LEVELS = (1.0, 1e200, 1e300, 1e-310, 2.0**-1070)


@pytest.mark.parametrize("level", LEVELS)
def test_overflow_and_underflow_give_the_exact_field_p(level):
    treated, control = np.arange(1, 7) * level, np.arange(7, 13) * level
    assert cohen_d(treated, control) == cohen_d(np.arange(1.0, 7), np.arange(7.0, 13))
    p = permutation_p(_fields(treated), _fields(control), False, 999, np.random.default_rng(0))
    assert p == 2 / 924 == _exact_field_p(np.arange(1.0, 7), np.arange(7.0, 13))
    row = randomization_test(
        _fields(treated), _fields(control), None, 999, np.random.default_rng(0), True
    )
    assert row["status"] == "ok" and row["p_value"] == 2 / 924


@pytest.mark.parametrize("level", LEVELS)
def test_overflow_and_underflow_give_the_cell_p_of_the_unscaled_values(level):
    treated, control = np.arange(1, 7) * level, np.arange(7, 13) * level
    test = cell_test(treated, control, 999, np.random.default_rng(4))
    plain = cell_test(np.arange(1.0, 7), np.arange(7.0, 13), 999, np.random.default_rng(4))
    assert test == plain and not test.unresolved and test.p < 0.01


def test_technical_units_at_1e200_give_the_unscaled_p():
    rng = np.random.default_rng(2)
    t_units = [[rng.normal(1, 0.3, 3) for _ in range(2)] for _ in range(4)]
    c_units = [[rng.normal(0, 0.3, 3) for _ in range(2)] for _ in range(4)]
    big = [[[f * 1e200 for f in u] for u in side] for side in (t_units, c_units)]
    plain = randomization_test(t_units, c_units, "technical_repeat", 999, np.random.default_rng(0))
    scaled = randomization_test(*big, "technical_repeat", 999, np.random.default_rng(0))
    assert plain["permutation_unit"] == "technical_repeat" and plain["status"] == "ok"
    assert scaled["p_value"] == plain["p_value"] == 2 / 70
    assert scaled["d_fields"] == pytest.approx(plain["d_fields"], rel=1e-14)


@pytest.mark.parametrize("seed", range(6))
def test_a_common_power_of_two_changes_no_result_bit_for_bit(seed):
    """Scaling by a power of two is exact, and d and the relative rules are invariant to a
    common scale: the scaled engines give the result of the values as given, bit for bit."""
    from morphocoverage.statistics import jcs_effect_size, scaled_by_power_of_two

    rng = np.random.default_rng(seed)
    treated = rng.normal(3, 1, int(rng.integers(3, 40))) * 10.0 ** rng.integers(-5, 5)
    control = rng.normal(2.5, 1, int(rng.integers(3, 40))) * 10.0 ** rng.integers(-5, 5)
    for k in (-900, -300, -7, 0, 9, 300, 900):
        t, c = np.ldexp(treated, k), np.ldexp(control, k)
        assert cohen_d(t, c) == cohen_d(treated, control)
        assert jcs_effect_size(t, c) == jcs_effect_size(treated, control)
        assert cell_test(t, c, 199, np.random.default_rng(1)) == cell_test(
            treated, control, 199, np.random.default_rng(1)
        )
        assert permutation_p(
            _fields(t[:8]), _fields(c[:8]), False, 999, np.random.default_rng(1)
        ) == permutation_p(_fields(treated[:8]), _fields(control[:8]), False, 999, None)
    scaled = scaled_by_power_of_two(treated * 1e300, control)
    assert 0.5 <= np.abs(np.concatenate(scaled)).max() < 1


def test_the_engines_refuse_values_that_are_not_finite():
    with pytest.raises(ValueError, match="finite"):
        cell_test(np.array([1.0, np.nan, 2.0]), np.array([1.0, 3.0]), 9, np.random.default_rng(0))


def _rational_parts(values: list[Fraction], chosen: tuple[int, ...]) -> tuple[Fraction, Fraction]:
    inside = set(chosen)
    a = [values[i] for i in chosen]
    b = [values[i] for i in range(len(values)) if i not in inside]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    within = sum((x - ma) ** 2 for x in a) + sum((x - mb) ** 2 for x in b)
    return ma - mb, within / (len(values) - 2)


NEAR_BOUNDARY = [
    # (treated, control): near separations, near-constant values at offsets, ties
    ([0.0, 2.0**-28, 2.0**-27], [1.0, 1.0 + 2.0**-28, 1.0 + 2.0**-27, 1.0]),
    ([1e6, 1e6 + 2.0**-30, 1e6 + 2.0**-29], [1e6 + 1e-3, 1e6 + 1e-3 + 2.0**-30, 1e6]),
    ([1.0, 2.0, 2.0, 3.0], [2.0, 3.0, 3.0, 4.0, 4.0]),
    ([5e199, 5e199 + 2.0**640, 7e199], [9e199, 9e199, 9e199 + 2.0**641]),
]


@pytest.mark.parametrize(("treated", "control"), NEAR_BOUNDARY)
def test_the_error_bounds_hold_for_every_labelling(treated, control):
    """The fast and direct bounds contain the exact difference of means and pooled variance
    of every labelling (the scaled, centred values the engines compute on)."""
    sums = CentredSums.of(np.array(treated), np.array(control))
    values = [Fraction(float(v)) for v in sums.centred]
    n, size = sums.n, sums.size
    rows = np.array(list(combinations(range(size), n)))
    others = np.array([[i for i in range(size) if i not in set(r)] for r in rows])
    fast = sums.fast_parts(rows if n <= size - n else others, n <= size - n)
    direct = sums.direct_parts(rows, others)
    for k, chosen in enumerate(rows):
        difference, pooled = _rational_parts(values, tuple(chosen))
        for parts in (fast, direct):
            assert abs(Fraction(float(parts.difference[k])) - difference) <= Fraction(
                float(parts.difference_error[k])
            )
            assert abs(Fraction(float(parts.pooled[k])) - pooled) <= Fraction(
                float(parts.pooled_error[k])
            )


@pytest.mark.parametrize(("treated", "control"), NEAR_BOUNDARY)
def test_near_boundary_field_tests_give_the_exact_p(treated, control):
    treated, control = np.array(treated), np.array(control)
    expected = _exact_field_p(treated, control)
    p = permutation_p(_fields(treated), _fields(control), False, 999, np.random.default_rng(0))
    assert p == expected


def test_shuffles_the_bound_cannot_certify_are_scored_directly(monkeypatch):
    """A labelling whose fast bound straddles the observed |d| is recomputed directly, and
    only such labellings (the identity and its mirror, here)."""
    from morphocoverage.sampling_unit import _units

    calls = []
    direct = _units._direct_parts

    def counting(items, inside):
        calls.append(len(inside))
        return direct(items, inside)

    monkeypatch.setattr(_units, "_direct_parts", counting)
    treated, control = np.array([0.0, 2.0**-26, 1.0]), np.array([1.0 + 2.0**-26, 2.0, 2.0])
    p = permutation_p(_fields(treated), _fields(control), False, 999, np.random.default_rng(0))
    assert p == _exact_field_p(treated, control)
    assert calls[0] == 1  # the observed assignment, always directly
    assert sum(calls[1:]) < comb(6, 3)


def test_an_uncertain_spread_and_an_undefined_variance_are_undecided():
    """A labelling whose kind of result its bounds cannot certify is undecided (scored
    directly, and the test unresolved when it stays so), never read as zero spread."""
    from morphocoverage.sampling_unit import _null_counts

    parts = _null_counts.Parts(
        np.array([1.0, 1.0]),
        np.array([1e-26, 1.0]),
        np.array([0.0, 0.0]),
        np.array([1e-24, 0.0]),
    )
    # A spread whose bound straddles the zero-spread threshold (1e-12 of scale 1): undecided.
    assert _null_counts.undecided(parts, 1.0).tolist() == [True, False]
    # An undefined variance is undecided, never zero spread.
    nan_parts = _null_counts.Parts(
        np.array([1.0]), np.array([np.nan]), np.array([0.0]), np.array([0.0])
    )
    assert _null_counts.undecided(nan_parts, 1.0).tolist() == [True]


# --- One family mask, through every table, text and plot (ChatGPT review bs, blocker 2) ----


def test_refinement_counts_unresolved_tests_in_the_family_size():
    """A family of many unresolved tests and one low p: the low p is rerun with the shuffles
    of the whole family (unresolved counted), never of the resolved tests alone."""
    from morphocoverage.sampling_unit.contrast_cells import permutations_for, refined

    seen = []

    def rerun(count, rng):
        seen.append(count)
        return 0.001

    k = 60
    p = pd.Series([0.01] + [np.nan] * k)
    unresolved = np.array([False] + [True] * k)
    values, counts = refined(
        p,
        pd.Series(["family"] * (k + 1)),
        pd.Series([99] * (k + 1)),
        {0: rerun},
        lambda index: np.random.default_rng(0),
        unresolved=unresolved,
    )
    assert seen == [permutations_for(k + 1, 99)] == [1220]
    assert values[0] == 0.001 and np.isnan(values[1:]).all() and np.isnan(counts[1:]).all()
    # Without the mask the family would hold one test, and no rerun be needed.
    seen.clear()
    refined(p, pd.Series(["family"] * (k + 1)), pd.Series([99] * (k + 1)), {0: rerun}, None)
    assert seen == []


def test_the_discovery_gate_reruns_with_the_full_family():
    """``_gated``: the low p is rerun for a family counting the unresolved tests."""
    k = 30
    tests = pd.DataFrame(
        {
            "feature": [f"f{i}" for i in range(k + 1)],
            "condition": ["drug"] * (k + 1),
            "control_condition": ["ctrl"] * (k + 1),
            "d": [1.0] * (k + 1),
            "p_cells": [0.01] + [np.nan] * k,
            "p_paired": [np.nan] * (k + 1),
            "p_paired_raw": [np.nan] * (k + 1),
            "change": [np.nan] * (k + 1),
            "paired_values": ["normalised"] * (k + 1),
            "repeats": [1] * (k + 1),
            "repeat_sd": [np.nan] * (k + 1),
            "fields_sd": [np.nan] * (k + 1),
            "permutations": [99.0] + [np.nan] * k,
            "status": ["ok"] + [UNRESOLVED] * k,
        }
    )
    seen = []

    def rerun(count, rng):
        seen.append(count)
        return 1 / (count + 1)

    gated = _gated(tests, {"drug": {"r1"}}, {0: rerun}, None, 0, 0.05, 1)
    assert seen == [620]  # ceil(31 / 0.05)
    assert gated.loc[0, "q_cells"] == pytest.approx(min(1.0, 31 / 621))
    assert gated["q_cells"][1:].isna().all() and not gated["passes"][1:].any()


def test_an_unreachable_test_is_decided_before_it_runs_never_after_an_unresolved_one():
    treated, control = _at_threshold()
    rng = np.random.default_rng(0)
    state = copy.deepcopy(rng.bit_generator.state)
    row = randomization_test(_fields(treated), _fields(control), None, 999, rng, True, reach=1e-9)
    assert row["status"] != UNRESOLVED and np.isnan(row["p_value"])
    assert row["status"].startswith("too few technical repeats") and not row["p_exact"]
    assert rng.bit_generator.state == state  # not run at all
    reached = randomization_test(
        _fields(treated), _fields(control), None, 999, np.random.default_rng(0), True, reach=0.05
    )
    assert reached["status"] == UNRESOLVED


def test_the_contrast_sets_aside_an_unreachable_unresolved_test_by_the_resolved_rule():
    from morphocoverage.sampling_unit.contrast import UNREACHABLE, _without_unreachable

    table = pd.DataFrame(
        {
            "p_value": [np.nan, 0.01, np.nan, np.nan],
            "p_bonferroni": [np.nan] * 4,
            "p_exact": [False, True, False, False],
            "p_floor": [0.2, 0.001, 0.001, np.nan],
            "status": [UNRESOLVED, "ok", UNRESOLVED, "fewer than 2 fields"],
        }
    )
    out = _without_unreachable(table.copy())
    # 0.2 cannot reach 0.05 among the 3 tests run: set aside like a resolved one would be.
    assert out["status"].tolist() == [UNREACHABLE, "ok", UNRESOLVED, "fewer than 2 fields"]


def _unresolved_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One repeat: ``drug`` against ``ctrl`` at the zero-spread threshold (negative, so no
    normalisation), ``drug2`` an ordinary shift; one value a field."""
    treated, control = _at_threshold()
    other = -1e6 + np.random.default_rng(1).normal(0.5, 1, 6)
    rows = [
        {
            "condition": condition,
            "biological_repeat": "r1",
            "repeat_group": "r1",
            "position_id": f"{condition}-{i}",
            "x": value,
        }
        for condition, values in (("drug", -treated), ("ctrl", -control), ("drug2", other))
        for i, value in enumerate(values)
    ]
    objects = pd.DataFrame(rows)
    return objects, objects.drop(columns="x").drop_duplicates().reset_index(drop=True)


def test_every_table_and_text_of_the_contrast_marks_the_unresolved_test():
    from morphocoverage.sampling_unit import condition_contrast

    objects, fovs = _unresolved_dataset()
    contrast = condition_contrast(
        objects,
        fovs,
        feature="x",
        control={"condition": "ctrl"},
        fields_independent=True,
        observation_unit="cell",
        n_permutations=199,
    )
    cells = contrast.cells.set_index("condition")
    assert cells.loc["drug", "unresolved"] == ["p_cells"]
    assert np.isnan(cells.loc["drug", "p_cells"]) and np.isnan(cells.loc["drug", "q_cells"])
    assert np.isnan(cells.loc["drug", "permutations"])  # as a lost rerun's (review of #681)
    assert cells.loc["drug2", "q_cells"] == pytest.approx(
        benjamini_hochberg(np.array([1.0, cells.loc["drug2", "p_cells"]]))[1]
    )
    table = contrast.table.set_index("condition")
    assert table.loc["drug", "status"] == UNRESOLVED and np.isnan(table.loc["drug", "p_value"])
    assert table.loc["drug2", "p_bonferroni"] == pytest.approx(
        min(1.0, 2 * table.loc["drug2", "p_value"])
    )
    text = contrast.summary()
    assert "p unresolved (beyond the precision of the values)" in text
    assert "one value everywhere" not in text and "no spread" not in text


def test_discovery_and_ranking_mark_the_unresolved_test_end_to_end():
    from morphocoverage.sampling_unit import feature_discovery

    objects, fovs = _unresolved_dataset()
    tests = feature_discovery(
        objects,
        fovs,
        features=["x"],
        control={"condition": "ctrl"},
        observation_unit="cell",
        n_permutations=199,
    ).tests.set_index("condition")
    assert tests.loc["drug", "status"] == UNRESOLVED and np.isnan(tests.loc["drug", "q_cells"])
    assert tests.loc["drug2", "q_cells"] == pytest.approx(
        min(1.0, 2 * tests.loc["drug2", "p_cells"])
    )
    ranking = feature_ranking(
        objects,
        fovs,
        features=["x"],
        control={"condition": "ctrl"},
        fields_independent=True,
        observation_unit="cell",
        n_permutations=199,
        random_state=0,
    )
    tests = ranking.tests.set_index("condition")
    assert tests.loc["drug", "status"] == UNRESOLVED
    assert tests.loc["drug2", "q_value"] == pytest.approx(
        min(1.0, 2 * tests.loc["drug2", "p_value"])
    )


def test_the_pairwise_plot_marks_the_unresolved_pair_apart_from_an_untested_one():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    from morphocoverage import plots_pairwise
    from morphocoverage.workflows import _html_plotly

    objects, fovs = _unresolved_dataset()
    table = plots_pairwise.pairwise_contrasts(
        objects, fovs, feature="x", control="ctrl", observation_unit="cell", n_permutations=199
    )
    pair = table[(table["first"] == "ctrl") & (table["second"] == "drug")].iloc[0]
    assert pair["status"] == UNRESOLVED and np.isnan(pair["q"])
    assert plots_pairwise._cells_p(pair["q"], pair["status"])[0] == plots_pairwise.UNRESOLVED_MARK
    assert plots_pairwise._cells_p(np.nan, "one value everywhere")[0] == "–"
    cell = _html_plotly._q_cell(pair, "ctrl", "drug")
    assert cell[2] == plots_pairwise.UNRESOLVED_MARK
    # The hover says what the "?" says: unresolved, not "not tested" (review of #681).
    assert cell[3].startswith("ctrl and drug: unresolved (the spread is at the zero-spread")
    assert "not tested" not in cell[3] and "unresolved (numerically" not in cell[3]
    # The other pairs are adjusted over three, the unresolved one counted as a p of 1.
    other = table[table["second"] == "drug2"]
    assert other["q"].tolist() == pytest.approx(
        benjamini_hochberg(np.array([1.0, *other["p"]]))[1:].tolist()
    )
    figure = pyplot.figure()
    figure.add_subplot()  # the plot the panels go under
    plots_pairwise.add_pairwise(figure, table, ["ctrl", "drug", "drug2"])
    texts = [t.get_text() for ax in figure.axes for t in ax.texts]
    assert plots_pairwise.UNRESOLVED_MARK in texts
    pyplot.close(figure)


def test_too_few_observations_is_not_one_value_everywhere():
    from morphocoverage import plots_pairwise

    a = pd.DataFrame({"repeat": ["r1"], "value": [1.0]})
    b = pd.DataFrame({"repeat": ["r1", "r1"], "value": [1.0, 2.0]})
    row = plots_pairwise._pair("x", ("a", "b"), a, b, False, 99, 0)
    assert row["status"] == plots_pairwise.TOO_FEW
    flat = pd.DataFrame({"repeat": ["r1"] * 5, "value": [1.0] * 5})
    assert plots_pairwise._pair("x", ("a", "b"), flat, flat, False, 99, 0)["status"] == (
        plots_pairwise.NO_SPREAD
    )
    test = {"too_few": True}
    assert _discovery_tests._untested(test, False) == _discovery_tests.TOO_FEW
    assert _discovery_tests._untested({"too_few": False}, False) == (_discovery_tests.NO_SPREAD)


@pytest.mark.parametrize("bit_generator", ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"])
def test_skipping_the_keys_leaves_every_generator_where_drawing_them_does(bit_generator):
    """``advance`` is used only where it skips exactly one step a double (PCG); other
    generators draw and discard, so the balanced test draws the same keys either way."""
    from morphocoverage.sampling_unit.contrast_cells import skip_doubles

    make = getattr(np.random, bit_generator)
    skipped, drawn = np.random.Generator(make(7)), np.random.Generator(make(7))
    skip_doubles(skipped, 2_500_001)
    drawn.random(2_500_001)
    assert skipped.random() == drawn.random()


def test_the_html_page_marks_the_unresolved_test(tmp_path):
    """The page itself, not only the tables it is built from: the pairwise data carry "?"
    and the unresolved reason for the unresolved pair, the cell-level table says it is
    unresolved, and nothing calls it flat."""
    import json
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    from morphocoverage import FixedFOVStrategy
    from morphocoverage.plots_pairwise import UNRESOLVED_MARK
    from morphocoverage.workflows import Setup, html_report, report

    objects, fovs = _unresolved_dataset()
    setup = Setup(
        readout="x",
        control={"condition": "ctrl"},
        observation_unit="cell",
        rules=(FixedFOVStrategy(4),),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = html_report(report(objects, fovs, setup), objects, fovs, tmp_path).read_text()
    start = page.index('"pairwise":')
    pairwise, _ = json.JSONDecoder().raw_decode(page, start + len('"pairwise":'))
    names = pairwise["names"]
    ctrl, drug = names.index("ctrl"), names.index("drug")
    assert pairwise[CELL_PANEL]["text"][ctrl][drug] == UNRESOLVED_MARK
    reason = UNRESOLVED.removeprefix("numerically unresolved: ")
    assert pairwise[CELL_PANEL]["hover"][ctrl][drug] == f"ctrl and drug: unresolved ({reason})"
    assert "p unresolved (beyond the precision of the values)" in page
    assert "one value everywhere" not in page and "no spread" not in page


# --- Every sentence sizes the family by the correction's mask (review of #681, L55) -------


def test_the_texts_size_the_family_with_the_unresolved_test():
    """The contrast's Bonferroni count, the ranking's and the discovery's test counts and the
    ranking's floors read ``in_family``: the unresolved test counts, as in the correction
    (Bonferroni p = 2 p and q = 2 p over 2 tests, never "over 1")."""
    import dataclasses
    import re

    from morphocoverage.sampling_unit import condition_contrast, feature_discovery

    objects, fovs = _unresolved_dataset()
    settings = {"control": {"condition": "ctrl"}, "observation_unit": "cell"}
    contrast = condition_contrast(
        objects, fovs, feature="x", fields_independent=True, n_permutations=199, **settings
    )
    table = contrast.table.set_index("condition")
    assert table.loc["drug2", "p_bonferroni"] == pytest.approx(2 * table.loc["drug2", "p_value"])
    short = " ".join(contrast.summary().split())
    full = " ".join(contrast.summary(detail="full").split())
    assert "Bonferroni-corrected over 2 comparisons" in short
    assert "(Bonferroni over 2 comparisons: " in full
    assert "over 1 comparison" not in short + full
    ranking = feature_ranking(
        objects,
        fovs,
        features=["x"],
        fields_independent=True,
        n_permutations=199,
        random_state=0,
        **settings,
    )
    for text in (ranking._head(), ranking._short_head(), ranking.summary()):
        flat = " ".join(text.split())
        assert not re.search(r"\b1 test\b", flat), flat
    assert "over the 2 tests" in " ".join(ranking._head().split())
    assert ranking.ranking["tests"].tolist() == [2]
    # The floors: at 0.03 a lone contrast reaches 0.05 among 1 test, not among the 2 tested.
    floored = dataclasses.replace(
        ranking, tests=ranking.tests.assign(p_floor=0.03, permutation_unit="field")
    )
    floors = " ".join(" ".join(floored._floors()).split())
    assert "corrected over the 2 tests" in floors and "q = 0.06" in floors
    discovery = feature_discovery(objects, fovs, features=["x"], n_permutations=199, **settings)
    flat = " ".join(discovery.summary().split())
    assert "sub-experiment: 2 tests" in flat and not re.search(r"\b1 test\b", flat)
    assert discovery.ranking["tests"].tolist() == [2]
    # Two families, A = {drug (unresolved)} and B = {drug2, drug3}: sized 1 and 2, as the
    # correction sizes them, never "3 tests" over one family.
    tests = discovery.tests.assign(
        experiment=["A" if c == "drug" else "B" for c in discovery.tests["condition"]]
    )
    extra = tests[tests["condition"] == "drug2"].assign(condition="drug3")
    split = dataclasses.replace(discovery, tests=pd.concat([tests, extra], ignore_index=True))
    head = " ".join(split._head().split())
    assert "sub-experiment: 1 to 2 tests in each of 2 sub-experiments" in head, head


# --- A test the rerun leaves unresolved keeps the status (review of #681, L55) ------------


def _ten_low_tests() -> dict:
    rng = np.random.default_rng(5)
    return {
        f"low{i}": {
            "treated_by_repeat": {"r1": rng.normal(3, 1, 30)},
            "control_by_repeat": {"r1": rng.normal(0, 1, 30)},
            "control_all": {"r1": rng.normal(0, 1, 30)},
            "control_condition": "ctrl",
        }
        for i in range(10)
    }


def test_a_test_unresolved_only_on_the_rerun_stays_unresolved_in_its_family(monkeypatch):
    """10 tests at p <= 0.05 rerun at B = 200; the first comes back unresolved on the rerun
    only: it is marked unresolved, stays in the family as p = 1 (q of the others 10/9 of
    their p), never drops out of the correction as an untested row."""
    from morphocoverage.sampling_unit import _refine, contrast_cells
    from morphocoverage.sampling_unit._cell_sums import CellTest

    pooled = _ten_low_tests()
    first = pooled["low0"]["treated_by_repeat"]["r1"][0]
    original = _refine.cell_test

    def flaky(treated, control, count, rng):
        result = original(treated, control, count, rng)
        if count > 99 and treated[0] == first:
            return CellTest(result.d, np.nan, True)
        return result

    monkeypatch.setattr(_refine, "cell_test", flaky)
    table = cell_table(pooled, pd.DataFrame(), 99, lambda *key: np.random.default_rng(0))
    assert contrast_cells.permutations_for(10, 99) == 200
    assert table.loc[0, "unresolved"] == ["p_cells"]
    assert np.isnan(table.loc[0, "p_cells"]) and np.isnan(table.loc[0, "q_cells"])
    # No shuffles behind a lost rerun's p (NaN), as for a test unresolved at the first count.
    assert np.isnan(table.loc[0, "permutations"])
    rest = table.iloc[1:]
    assert (rest["permutations"] == 200).all() and (rest["unresolved"].map(len) == 0).all()
    expected = benjamini_hochberg(np.r_[1.0, rest["p_cells"].to_numpy()])[1:]
    assert rest["q_cells"].to_numpy() == pytest.approx(expected)
    assert rest["q_cells"].to_numpy() == pytest.approx(rest["p_cells"].to_numpy() * 10 / 9)


def test_the_discovery_gate_marks_a_test_the_rerun_leaves_unresolved(monkeypatch):
    """``_gated``: a sample rerun that comes back unresolved marks the test ``UNRESOLVED``
    before the correction, which counts it as p = 1."""
    from morphocoverage.sampling_unit import _refine
    from morphocoverage.sampling_unit._cell_sums import CellTest

    k = 10
    rng = np.random.default_rng(3)
    samples = {i: [(rng.normal(3, 1, 30), rng.normal(0, 1, 30))] for i in range(k)}
    lost = samples[0][0][0][0]
    original = _refine.cell_test

    def flaky(treated, control, count, generator):
        result = original(treated, control, count, generator)
        return CellTest(result.d, np.nan, True) if treated[0] == lost else result

    monkeypatch.setattr(_refine, "cell_test", flaky)
    tests = pd.DataFrame(
        {
            "feature": [f"f{i}" for i in range(k)],
            "condition": ["drug"] * k,
            "control_condition": ["ctrl"] * k,
            "d": [1.0] * k,
            "p_cells": [0.01] * k,
            "p_paired": [np.nan] * k,
            "p_paired_raw": [np.nan] * k,
            "change": [np.nan] * k,
            "paired_values": ["normalised"] * k,
            "repeats": [1] * k,
            "repeat_sd": [np.nan] * k,
            "fields_sd": [np.nan] * k,
            "permutations": [99.0] * k,
            "status": ["ok"] * k,
        }
    )
    gated = _gated(tests, {"drug": {"r1"}}, samples, None, 0, 0.05, 1)
    assert gated.loc[0, "status"] == UNRESOLVED
    assert np.isnan(gated.loc[0, "p_cells"]) and np.isnan(gated.loc[0, "q_cells"])
    assert not gated.loc[0, "passes"]
    assert np.isnan(gated.loc[0, "permutations"])  # no shuffles behind the lost p
    rest = gated.iloc[1:]
    expected = benjamini_hochberg(np.r_[1.0, rest["p_cells"].to_numpy()])[1:]
    assert rest["q_cells"].to_numpy() == pytest.approx(expected)


# --- Near the float64 limit and through a CSV (review of #681) ----------------------------


def test_field_means_near_the_float64_limit_give_the_unscaled_d():
    """Fields of two values near 1.6e308: their plain means overflow (an infinite mean, a
    false perfect separation, d = -inf); the scaled means give the d of the same values at
    1, bit for bit, as a power of two changes no d."""
    big, small = 2.0**1020, 1.0
    sides = [
        [[[np.array([level * k, level * k]) for k in ks]] for ks in (range(1, 7), range(7, 13))]
        for level in (big, small)
    ]
    with np.errstate(over="ignore", invalid="ignore"):
        near = randomization_test(*sides[0], None, 999, np.random.default_rng(0), True)
    unit = randomization_test(*sides[1], None, 999, np.random.default_rng(0), True)
    assert np.isfinite(near["d_fields"]) and near["d_fields"] == unit["d_fields"]
    assert near["p_value"] == unit["p_value"] == pytest.approx(2 / 924)


def test_a_normalisation_that_overflows_leaves_the_normalised_test_out():
    """Treated values near 1e10 over a control mean near 2e-300 overflow float64 when
    normalised: the normalised test is left out (as for a control mean that cannot divide),
    and the raw test and the rest of the table are given, never a ValueError."""
    from morphocoverage.sampling_unit.contrast_cells import normalised

    control = np.array([1e-300, 2e-300, 3e-300, 2e-300, 1e-300])
    pooled = {
        "x": {
            "treated_by_repeat": {"r1": np.array([1e10, 2e10, 3e10, 4e10, 5e10])},
            "control_by_repeat": {"r1": control},
            "control_all": {"r1": control},
            "control_condition": "ctrl",
        }
    }
    assert normalised({"r1": np.array([1e10])}, {"r1": control}) is None
    with np.errstate(over="ignore", invalid="ignore"):
        table = cell_table(pooled, pd.DataFrame(), 99, lambda *key: np.random.default_rng(0))
    row = table.iloc[0]
    assert np.isfinite(row["p_cells"]) and np.isfinite(row["d_cells"])
    assert np.isnan(row["p_cells_normalised"]) and np.isnan(row["d_cells_normalised"])
    assert row["unresolved"] == []


def test_every_engine_refuses_values_that_are_not_finite():
    """The field-level and balanced engines refuse what the cell-level one refuses."""
    from morphocoverage.sampling_unit.contrast_cells import balanced_draws

    good = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])]
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            permutation_p(
                _fields(np.array([1.0, bad, 2.0])),
                _fields(np.array([3.0, 4.0])),
                False,
                9,
                np.random.default_rng(0),
            )
        with pytest.raises(ValueError, match="finite"):
            balanced_draws([np.array([1.0, bad, 2.0]), *good[:1]], good, np.random.default_rng(0))


def test_the_unresolved_column_reads_back_from_a_csv(tmp_path):
    """The cell table written to a CSV and read back: ``unresolved`` comes back as the text
    pandas writes (``"['p_cells']"``), which the reading and the cell text read as the list,
    never as "not unresolved"."""
    import io

    from morphocoverage.sampling_unit import cells_text
    from morphocoverage.sampling_unit._reading_cells import _cell_version, unresolved_columns

    objects, fovs = _unresolved_dataset()
    from morphocoverage.sampling_unit import condition_contrast

    contrast = condition_contrast(
        objects,
        fovs,
        feature="x",
        control={"condition": "ctrl"},
        fields_independent=True,
        observation_unit="cell",
        n_permutations=199,
    )
    path = tmp_path / "cells.csv"
    contrast.cells.to_csv(path, index=False)
    back = pd.read_csv(path).set_index("condition", drop=False)
    assert back.loc["drug", "unresolved"] == "['p_cells']"
    assert back.loc["drug2", "unresolved"] == "[]"
    row = contrast.cells.set_index("condition", drop=False).loc["drug"]
    assert _cell_version(back.loc["drug"])[:3] == pytest.approx(_cell_version(row)[:3], nan_ok=True)
    assert _cell_version(back.loc["drug"])[0] == "raw" and np.isnan(
        _cell_version(back.loc["drug"])[2]
    )
    assert cells_text._as_provided(back) == cells_text._as_provided(contrast.cells)
    both = io.StringIO(pd.DataFrame({"u": [["p_cells", "p_cells_normalised"]]}).to_csv())
    assert unresolved_columns(pd.read_csv(both)["u"][0]) == ["p_cells", "p_cells_normalised"]
    assert unresolved_columns(np.nan) == [] and unresolved_columns(None) == []
    with pytest.raises(ValueError, match="list of p columns"):
        unresolved_columns("p_cells")


def test_refined_flags_a_test_the_rerun_leaves_unresolved(monkeypatch):
    """``refined`` keeps its ``(p, shuffles)`` return and sets the flag of a test whose
    rerun is unresolved in the ``unresolved`` array it is given."""
    from morphocoverage.sampling_unit import _refine
    from morphocoverage.sampling_unit._cell_sums import CellTest
    from morphocoverage.sampling_unit.contrast_cells import refined

    monkeypatch.setattr(_refine, "cell_test", lambda t, c, n, rng: CellTest(1.0, np.nan, True))
    samples = [(np.arange(5.0), np.arange(5.0) + 3)]
    flags = np.zeros(10, dtype=bool)
    values, counts = refined(
        pd.Series([0.01] * 10),
        pd.Series(["family"] * 10),
        pd.Series([99] * 10),
        {0: samples},
        lambda index: np.random.default_rng(0),
        unresolved=flags,
    )
    assert flags.tolist() == [True] + [False] * 9
    assert np.isnan(values[0]) and np.isnan(counts[0]) and (values[1:] == 0.01).all()
    assert (counts[1:] == 99).all()  # no shuffles behind a lost rerun, as a first-count one
    for bad in (
        np.zeros(10, dtype=bool).view(),
        np.zeros(10, dtype=int),
        [False] * 10,
        np.zeros(9, dtype=bool),
    ):
        if isinstance(bad, np.ndarray) and bad.dtype == bool and len(bad) == 10:
            bad.flags.writeable = False  # what pandas' copy-on-write hands out
        with pytest.raises(ValueError, match="writable boolean array"):
            refined(
                pd.Series([0.01] * 10),
                pd.Series(["family"] * 10),
                pd.Series([99] * 10),
                {},
                lambda index: np.random.default_rng(0),
                unresolved=bad,
            )


def test_the_shared_family_withholds_a_test_it_leaves_unresolved():
    """``_families._shared_cells``: a test unresolved in the discovery's shared family (its
    rerun included) has no p or q in the contrast's cells either, and is listed there as
    unresolved; never the contrast's own finite p and q."""
    from morphocoverage.workflows._families import _shared_cells

    cells = pd.DataFrame(
        {
            "condition": ["drug", "drug2"],
            "d_cells": [0.5, 0.7],
            "p_cells": [0.01, 0.02],
            "q_cells": [0.02, 0.02],
            "unresolved": [[], []],
        }
    )
    mine = pd.DataFrame(
        {
            "d": [0.5, 0.7],
            "p_cells": [np.nan, 0.03],
            "q_cells": [np.nan, 0.06],
            "status": [UNRESOLVED, "ok"],
            "normalised": [False, False],
            "balanced": [False, False],
        },
        index=pd.Index(["drug", "drug2"], name="condition"),
    )
    _shared_cells(cells, mine)
    assert np.isnan(cells.loc[0, "p_cells"]) and np.isnan(cells.loc[0, "q_cells"])
    assert cells.loc[0, "d_cells"] == 0.5 and cells.loc[0, "unresolved"] == ["p_cells"]
    assert cells.loc[1, ["p_cells", "q_cells"]].tolist() == [0.03, 0.06]
    assert cells.loc[1, "unresolved"] == []


def test_the_unresolved_column_reads_back_from_parquet(tmp_path):
    """A Parquet round trip gives the list back as a numpy array: read as the list."""
    from morphocoverage.sampling_unit._reading_cells import unresolved_columns

    assert unresolved_columns(np.array(["p_cells"], dtype=object)) == ["p_cells"]
    assert unresolved_columns(np.array([], dtype=object)) == []
    pytest.importorskip("pyarrow")
    path = tmp_path / "cells.parquet"
    pd.DataFrame({"unresolved": [["p_cells"], []]}).to_parquet(path)
    back = pd.read_parquet(path)["unresolved"]
    assert isinstance(back[0], np.ndarray)
    assert [unresolved_columns(value) for value in back] == [["p_cells"], []]


# --- ChatGPT review bv: the counterexamples of its blockers B1, B2 and B4 -------------------

_WIDE = 2.0**1020  # A of review bv, B2: fields [A, -A, 3k s] with s = 2**-1020
_TINY = 2.0**-1020


def _wide_fields() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Review bv's 12 fields ``[A, -A, 3 k s]``, k = 1..6 treated and 7..12 control: every
    value finite and exact, the field means ``k s`` (sorted within each field, as
    ``side_units`` gives them)."""
    fields = [np.sort(np.array([_WIDE, -_WIDE, 3 * k * _TINY])) for k in range(1, 13)]
    return fields[:6], fields[6:]


def _exact_wide_p() -> Fraction:
    """The exact p of review bv's fields, by rational enumeration of |d| on the field means
    1..12 (times s, which d does not see): 2 of 924 assignments as extreme."""
    means = [Fraction(k) for k in range(1, 13)]

    def d_squared(inside: tuple[int, ...]) -> Fraction:
        t = [means[i] for i in inside]
        c = [m for i, m in enumerate(means) if i not in inside]
        mt, mc = sum(t) / 6, sum(c) / 6
        pooled = (sum((x - mt) ** 2 for x in t) + sum((x - mc) ** 2 for x in c)) / 10
        return (mt - mc) ** 2 / pooled

    observed = d_squared(tuple(range(6)))
    extreme = sum(d_squared(inside) >= observed for inside in combinations(range(12), 6))
    return Fraction(extreme, comb(12, 6))


def test_fields_spanning_the_float_range_keep_their_effect():
    """Review bv, B2: one power of two scaled the small values of ``[2**1020, -2**1020, 3 k
    2**-1020]`` to 0, so the field means read as not varying; the exact p is 2/924."""
    treated, control = _wide_fields()
    assert _exact_wide_p() == Fraction(2, 924)
    row = randomization_test([treated], [control], None, 999, np.random.default_rng(0), True)
    assert row["status"] == "ok" and row["p_exact"]
    assert row["p_value"] == float(Fraction(2, 924))
    assert row["d_fields"] ** 2 == pytest.approx(72 / 7, rel=1e-12)
    p = permutation_p([treated], [control], False, 999, np.random.default_rng(0))
    assert p == float(Fraction(2, 924))


def test_field_means_beyond_any_exact_scale_are_unresolved_never_flat():
    """Review bv, B2: field means a power of two cannot scale exactly (``2**1023`` beside
    ``3 * 2**-1074``) give the unresolved status, no d and no p, never "do not vary"."""
    big, small = 2.0**1023, 3 * 2.0**-1074
    treated = [np.array([big]), np.array([small]), np.array([2 * small])]
    control = [np.array([small * 4]), np.array([small * 5]), np.array([small * 6])]
    row = randomization_test([treated], [control], None, 99, np.random.default_rng(0), True)
    assert row["status"] == UNRESOLVED
    assert np.isnan(row["p_value"]) and np.isnan(row["d_fields"])
    assert np.isnan(permutation_p([treated], [control], False, 99, np.random.default_rng(0)))


@pytest.mark.parametrize("smallest", [5e-324, 1e-310, 3e-308])
def test_field_means_beside_a_subnormal_are_resolved_when_a_scale_is_exact(smallest):
    """Review of #685: field means of 1, .9, .8, .95 against ``smallest``, .1, .2, .15 were
    unresolved with d NaN, since scaling 1 into [0.5, 1) rounds the subnormal mean; they need
    no scaling at all, and the exact p is 1/35 (the smallest of 4 against 4), as before #685."""
    treated, control = np.array([1, 0.9, 0.8, 0.95]), np.array([smallest, 0.1, 0.2, 0.15])
    assert _exact_p(treated, control) == 1 / 35
    row = randomization_test(
        _fields(treated), _fields(control), None, 999, np.random.default_rng(0), True
    )
    assert row["status"] == "ok" and row["p_exact"] and row["p_value"] == 1 / 35
    assert row["d_fields"] == cohen_d(treated, control) == pytest.approx(9.36864070030592)
    p = permutation_p(_fields(treated), _fields(control), False, 999, np.random.default_rng(0))
    assert p == 1 / 35


def test_an_exact_scale_is_the_usual_one_wherever_it_loses_no_digit():
    """``scaled_exactly``: into [0.5, 1) where that is exact (bit for bit as before), by the
    largest exact power of two below it otherwise, and False only when none is exact with
    the squares below the overflow."""
    from morphocoverage._binary_scale import scaled_by_power_of_two, scaled_exactly

    usual = np.array([3e200, -1e190, 0.0])
    (scaled,), exact = scaled_exactly(usual)
    assert exact and np.array_equal(scaled, scaled_by_power_of_two(usual)[0])
    (kept,), exact = scaled_exactly(np.array([1.0, 5e-324]))
    assert exact and kept.tolist() == [1.0, 5e-324]
    (down,), exact = scaled_exactly(np.array([2.0**400, 3 * 2.0**-1000]))
    assert exact and down.tolist() == [2.0**326, 3 * 2.0**-1074]
    assert not scaled_exactly(np.array([2.0**1020, 2.0**-1020]))[1]


def test_the_cell_level_test_on_values_beyond_an_exact_scale_keeps_the_allowance_p():
    """Review bv, B2, the cell level: pooled, the observations of its fields have a true d
    near -1e-614 and every labelling's |d| within the tie allowance of it, so p = 1 is the
    allowance's p; the values the scale loses are below every threshold (``cell_test``)."""
    treated, control = _wide_fields()
    test = cell_test(np.concatenate(treated), np.concatenate(control), 99, np.random.default_rng(0))
    assert not test.unresolved and test.p == 1.0
    assert test.d == 0.0  # the true d, about -1e-614, rounds to 0


@pytest.mark.parametrize("offset", [1e20, 1e300])
def test_field_means_that_cancel_are_taken_exactly(offset):
    """Review bv, B2, without any loss to the scale: fields ``[-A, 3k, A]`` (sorted, as
    ``side_units`` gives them) averaged in order lose ``3k`` to ``-A``, so every field mean
    read 0 and the feature "did not vary"; their means are 1..12 and the exact p 2/924."""
    fields = [np.sort(np.array([offset, -offset, 3.0 * k])) for k in range(1, 13)]
    row = randomization_test([fields[:6]], [fields[6:]], None, 99, np.random.default_rng(0), True)
    assert row["status"] == "ok" and row["p_value"] == float(_exact_wide_p())
    assert row["d_fields"] ** 2 == pytest.approx(72 / 7, rel=1e-12)


def test_cohen_d_is_unchanged_by_the_values_its_scale_loses():
    """Review bv, B2, the audit of ``cohen_d``: a value the power of two loses is below the
    zero-spread threshold, so d agrees with exact rational arithmetic."""
    first = np.array([2.0**1000, 2.0**1000 + 2.0**980])
    second = np.array([2.0**-1000, 3 * 2.0**-1000])
    pooled = (Fraction(2**980) ** 2 / 2 + 2 * Fraction(2) ** -2000) / 2
    difference = Fraction(2**1000) + Fraction(2**979) - 2 * Fraction(2) ** -1000
    assert cohen_d(first, second) == pytest.approx(math.sqrt(difference**2 / pooled), rel=1e-15)


def test_a_control_mean_of_two_1e308_values_normalises():
    """Review bv, B2: two control values of 1e308 have the mean 1e308; ``np.mean`` overflowed
    to inf and the values were refused as having no fold change. The reason of a refusal is
    given (``normalisation_refusal``)."""
    from morphocoverage.sampling_unit.contrast_cells import normalised

    controls = {"r1": np.array([1e308, 1e308])}
    out = normalised({"r1": np.array([1e308, 5e307])}, controls)
    assert out is not None and out["r1"].tolist() == [1.0, 0.5]
    from morphocoverage.sampling_unit.contrast_cells import normalisation_refusal

    assert normalisation_refusal({"r1": np.array([1.0])}, controls) is None
    assert "exceeds float64" in normalisation_refusal(
        {"r1": np.array([1e10])}, {"r1": np.array([1e-300, 1e-300])}
    )
    assert "is negative" in normalisation_refusal(
        {"r1": np.array([1.0])}, {"r1": np.array([-1.0, -2.0])}
    )


def test_normalize_control_means_do_not_overflow():
    """Review bv, B2, the other normalisation route: ``normalize.control_means`` gives 1e308
    for two control values of 1e308, not an undefined mean."""
    from morphocoverage.normalize import control_means

    fovs = pd.DataFrame(
        {"position_id": ["f1", "f2"], "condition": ["ctrl", "ctrl"], "biological_repeat": "r1"}
    )
    objects = pd.DataFrame({"position_id": ["f1", "f2"], "x": [1e308, 1e308]})
    means = control_means(
        objects, fovs, feature_cols=["x"], control={"condition": "ctrl"}, repeat_col=None
    )
    assert means["x"].tolist() == [1e308]


def test_the_sign_flip_test_does_not_overflow():
    """Review bv, B4: four differences of 1e308 have the exact p 2/16 = 0.125; the unscaled
    means overflowed and gave 0.75. Ordinary differences keep their p."""
    from morphocoverage.sampling_unit.contrast_repeats import sign_flip_test

    assert sign_flip_test(np.full(4, 1e308), np.random.default_rng(0)) == (0.125, 0.125, True)
    from morphocoverage.sampling_unit.contrast_repeats import tested_differences

    ordinary = np.array([0.3, -0.1, 0.4, 0.2])
    assert sign_flip_test(ordinary, None)[0] == sign_flip_test(ordinary * 2.0**700, None)[0]
    tested = tested_differences(np.full(4, 1e308), np.full(4, -1e308))
    assert np.isfinite(tested).all()
    assert sign_flip_test(tested, np.random.default_rng(0))[0] == 0.125
    with pytest.raises(ValueError, match="finite differences"):
        sign_flip_test(np.array([np.inf, 1.0, 2.0]), np.random.default_rng(0))


def test_the_paired_sign_flip_across_repeats_does_not_overflow():
    """Review bv, B4, through the public route: six repeat differences near 1e308, all
    positive, give the exact sign-flip p 2/64 (their mean overflowed to inf)."""
    from morphocoverage.sampling_unit.contrast_repeats import across_repeats

    table = pd.DataFrame(
        {
            "condition": "drug",
            "control_condition": "ctrl",
            "biological_repeat": [f"r{i}" for i in range(6)],
            "mean": [1e308, 9e307, 8e307, 7e307, 6e307, 5e307],
            "control_mean": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "d_objects": 1.0,
        }
    )
    row = across_repeats(table, "biological_repeat", 0, log=False).iloc[0]
    assert row["p_sign_flip"] == 2 / 64 and np.isfinite(row["p_paired_t"])


def test_the_shared_family_clears_a_stale_unresolved_flag():
    """Review bv, B1: the contrast's own test was unresolved (``['p_cells']``, p and q NaN)
    and the discovery's shared one resolved (p 0.01, q 0.02): the finite p and q replace it
    and the flag goes, the other versions' flags staying."""
    from morphocoverage.workflows._families import _shared_cells

    cells = pd.DataFrame(
        {
            "condition": ["drug"],
            "d_cells": [0.5],
            "p_cells": [np.nan],
            "q_cells": [np.nan],
            "p_cells_normalised": [np.nan],
            "unresolved": [["p_cells", "p_cells_normalised"]],
        }
    )
    mine = pd.DataFrame(
        {
            "d": [0.5],
            "p_cells": [0.01],
            "q_cells": [0.02],
            "status": ["ok"],
            "normalised": [False],
            "balanced": [False],
        },
        index=pd.Index(["drug"], name="condition"),
    )
    _shared_cells(cells, mine)
    assert cells.loc[0, ["p_cells", "q_cells"]].tolist() == [0.01, 0.02]
    assert cells.loc[0, "unresolved"] == ["p_cells_normalised"]


def _refined(p: list[float], flags: np.ndarray | None, retests: dict | None = None) -> tuple:
    from morphocoverage.sampling_unit.contrast_cells import refined

    return refined(
        pd.Series(p),
        pd.Series(["family"] * len(p)),
        pd.Series([99] * len(p)),
        retests or {},
        lambda index: np.random.default_rng(0),
        unresolved=flags,
    )


def test_refined_refuses_aliased_or_contradictory_flags_and_a_lost_status(monkeypatch):
    """Review bv, B1: a writable zero-stride flag array (one flag for ten tests) is refused;
    a flagged test with a finite p is refused, never rerun; and a rerun lost without a flag
    array raises rather than return a NaN p that reads as no test."""
    from morphocoverage.sampling_unit import _refine
    from morphocoverage.sampling_unit._cell_sums import CellTest

    aliased = np.lib.stride_tricks.as_strided(
        np.zeros(1, dtype=bool), shape=(10,), strides=(0,), writeable=True
    )
    with pytest.raises(ValueError, match="not sharing memory"):
        _refined([0.01] * 10, aliased)
    contradictory = np.zeros(3, dtype=bool)
    contradictory[0] = True
    with pytest.raises(ValueError, match="flagged unresolved has a finite p"):
        _refined([0.01, 0.5, 0.5], contradictory)
    # A flagged test with no p is consistent: kept, never rerun.
    flags = contradictory.copy()
    values, _ = _refined([np.nan, 0.5, 0.5], flags)
    assert np.isnan(values[0]) and flags.tolist() == [True, False, False]
    monkeypatch.setattr(_refine, "cell_test", lambda t, c, n, rng: CellTest(1.0, np.nan, True))
    samples = [(np.arange(5.0), np.arange(5.0) + 3)]
    with pytest.raises(ValueError, match="pass refined an unresolved array"):
        _refined([0.01] * 10, None, {0: samples})
    # A strided but non-overlapping view is accepted and written through.
    base = np.zeros(20, dtype=bool)
    values, _ = _refined([0.01] * 10, base[::2], {0: samples})
    assert base[0] and not base[1:].any() and np.isnan(values[0])
