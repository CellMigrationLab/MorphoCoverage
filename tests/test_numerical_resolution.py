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
import importlib.util
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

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


# --- Numerical validity beyond the observed labelling (ChatGPT review bs, blocker 1) ---------

_TOOL = importlib.util.spec_from_file_location(
    "compare_statistics_0_2_0",
    Path(__file__).resolve().parents[1] / "tools" / "compare_statistics_0_2_0.py",
)
tool = importlib.util.module_from_spec(_TOOL)
_TOOL.loader.exec_module(tool)


def _exact_field_p(treated: np.ndarray, control: np.ndarray) -> float:
    """The exact field-level p of one value a field, by the tool's rational reference (the
    package's rules applied exactly, the tie allowance included)."""
    row = tool._exact_row(
        [Fraction(float(v)) for v in treated], [Fraction(float(v)) for v in control]
    )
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
            "paired_values": ["normalised"] * (k + 1),
            "repeats": [1] * (k + 1),
            "repeat_sd": [np.nan] * (k + 1),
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
    assert cell[2] == plots_pairwise.UNRESOLVED_MARK and UNRESOLVED in cell[3]
    # The other pairs are adjusted over three, the unresolved one counted as a p of 1.
    other = table[table["second"] == "drug2"]
    assert other["q"].tolist() == pytest.approx(
        benjamini_hochberg(np.array([1.0, *other["p"]]))[1:].tolist()
    )
    figure = pyplot.figure()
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
    flat = pd.DataFrame({"repeat": ["r1", "r1"], "value": [1.0, 1.0]})
    assert plots_pairwise._pair("x", ("a", "b"), flat, flat, False, 99, 0)["status"] == (
        plots_pairwise.NO_SPREAD
    )
    test = {"observations": 1, "control_observations": 5}
    assert _discovery_tests._untested(test, False) == _discovery_tests.TOO_FEW
    assert _discovery_tests._untested({**test, "observations": 5}, False) == (
        _discovery_tests.NO_SPREAD
    )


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
    assert pairwise["b"]["text"][ctrl][drug] == UNRESOLVED_MARK
    assert UNRESOLVED in pairwise["b"]["hover"][ctrl][drug]
    assert "p unresolved (beyond the precision of the values)" in page
    assert "one value everywhere" not in page and "no spread" not in page
