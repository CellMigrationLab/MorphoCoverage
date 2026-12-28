"""The three |d| randomization engines share one rule for zero spread, ties and the p-value
(``sampling_unit._null_counts``): each engine's observed statistic is ``statistics.cohen_d``
(or ``_units.separation_d``) on the same values, a shuffle whose sides do not vary is read
alike by all three, and ordinary data keep the p-values they had before the rules were
shared (pinned below at the same seeds). The tie rule, an allowance in d units, is tested
in ``tests/test_tie_rule.py``."""

from __future__ import annotations

import copy
import warnings
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest
from _helpers_exact_p import (
    NEAR_CONSTANT_TABLES,
    TIE_ABSOLUTE,
    TIE_RELATIVE,
    at_least_within_allowance,
    exact_field_means,
    exact_row,
)

from morphocoverage.sampling_unit import _null_counts, feature_ranking
from morphocoverage.sampling_unit._balanced import BalancedDesign
from morphocoverage.sampling_unit._null_counts import magnitude
from morphocoverage.sampling_unit._units import (
    _direct_separations,
    _membership,
    _separations,
    _shuffled_items,
    field_means,
    permutation_p,
    separation_d,
)
from morphocoverage.sampling_unit.contrast_cells import balanced_draws, cell_randomization
from morphocoverage.statistics import cohen_d, monte_carlo_p


def _units(rng: np.random.Generator, count: int, shift: float, offset: float) -> list:
    return [
        [rng.normal(offset + shift, 1, rng.integers(4, 15)) for _ in range(rng.integers(2, 5))]
        for _ in range(count)
    ]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("by_unit", [True, False])
def test_the_field_level_engine_observes_separation_d(seed, by_unit):
    rng = np.random.default_rng(seed)
    offset = (0.0, 1e4, -7.0)[seed % 3]
    t, c = _units(rng, 3, 0.5, offset), _units(rng, 4, 0.0, offset)
    items, n_treated = _shuffled_items(t, c, by_unit)
    scale = magnitude(np.concatenate(items))
    first = _membership([list(range(n_treated))], len(items))
    observed = _separations(items, first, scale)[0]
    expected = abs(separation_d(field_means(t), field_means(c)))
    assert observed == pytest.approx(expected, rel=1e-9)
    assert _direct_separations(items, first, scale)[0] == pytest.approx(expected, rel=1e-9)
    assert expected == pytest.approx(abs(cohen_d(field_means(t), field_means(c))), rel=1e-12)


def test_the_field_level_engine_reads_no_spread_as_separation_d_does():
    separated = [np.array([0.3]), np.array([0.3])], [np.array([0.1]), np.array([0.1])]
    constant = [np.array([0.1]), np.array([0.1])], [np.array([0.1]), np.array([0.1])]
    for first, second in (separated, constant):
        items = [*first, *second]
        observed = _separations(items, _membership([[0, 1]], 4), magnitude(np.concatenate(items)))[
            0
        ]
        expected = abs(separation_d(np.concatenate(first), np.concatenate(second)))
        assert observed == expected or (np.isnan(observed) and np.isnan(expected))
    items = [*separated[0], *separated[1]]
    assert np.isinf(_separations(items, _membership([[0, 1]], 4), 0.2)[0])
    assert np.isinf(_direct_separations(items, _membership([[0, 1]], 4), 0.2)[0])


@pytest.mark.parametrize("seed", range(6))
def test_the_cell_level_engine_observes_cohen_d(seed):
    rng = np.random.default_rng(seed)
    offset = (0.0, 1e4, -7.0)[seed % 3]
    treated = rng.normal(offset + 0.3, 2, rng.integers(10, 60))
    control = rng.normal(offset, 1, rng.integers(10, 60))
    d, p = cell_randomization(treated, control, 199, np.random.default_rng(seed))
    assert d == cohen_d(treated, control)
    assert d == pytest.approx(separation_d(treated, control), rel=1e-12)
    assert 0 < p <= 1


def test_a_constant_feature_gets_no_cell_level_p():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d, p = cell_randomization(np.full(8, 0.1), np.full(6, 0.1), 99, np.random.default_rng(0))
    assert np.isnan(d) and np.isnan(p)


def _exact_p(treated: np.ndarray, control: np.ndarray) -> float:
    """The share of every labelling whose |separation_d| reaches the observed one."""
    values, n = np.concatenate([treated, control]), len(treated)
    observed = abs(separation_d(treated, control))
    statistics = [
        abs(separation_d(values[list(chosen)], np.delete(values, list(chosen))))
        for chosen in combinations(range(len(values)), n)
    ]
    return float(np.mean([s >= observed * (1 - 1e-9) for s in statistics]))


def test_a_shuffle_without_spread_on_either_side_counts_as_a_perfect_separation():
    """A two-valued feature: 2 of the 70 labellings put one value on each side, a perfect
    separation (an infinite |d|, at least as extreme as any). Before the shared rule the
    cell-level null computed their pooled variance as a rounding-negative number, took its
    square root as NaN and never counted them (p 0.458 against the exact 0.486)."""
    treated, control = np.array([0.7, 0.7, 0.7, 0.1]), np.array([0.1, 0.1, 0.1, 0.7])
    exact = _exact_p(treated, control)
    assert exact == pytest.approx(34 / 70)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, p = cell_randomization(treated, control, 20000, np.random.default_rng(0))
    assert abs(p - exact) < 0.012  # about 3 Monte Carlo SEs; the miscount was 0.028


def _repeats(seed: int, sizes: tuple[tuple[int, ...], tuple[int, ...]]) -> tuple[list, list]:
    rng = np.random.default_rng(seed)
    treated = [rng.normal(10.4, 1.5, n) for n in sizes[0]]
    control = [rng.normal(10.0, 1.0, n) for n in sizes[1]]
    return treated, control


@pytest.mark.parametrize("normalise", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_the_balanced_engine_observes_cohen_d_when_one_draw_holds_every_observation(
    seed, normalise
):
    treated, control = _repeats(seed, ((12, 12, 12), (9, 9, 9)))
    d = balanced_draws(treated, control, np.random.default_rng(seed), normalise)[0]
    if normalise:
        means = [c.mean() for c in control]
        treated = [t / m for t, m in zip(treated, means, strict=True)]
        control = [c / m for c, m in zip(control, means, strict=True)]
    assert d == pytest.approx(cohen_d(np.concatenate(treated), np.concatenate(control)), rel=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_the_balanced_engine_observes_the_median_cohen_d_of_its_draws(seed):
    treated, control = _repeats(seed, ((12, 20, 15), (14, 9, 18)))
    pools = [np.concatenate([t, c]) for t, c in zip(treated, control, strict=True)]
    rng = np.random.default_rng(seed)
    design, taken = BalancedDesign.of(pools, [len(t) for t in treated], 30, copy.copy(rng), False)
    picks_t, picks_c = design.draws(copy.copy(rng))
    d = [
        cohen_d(
            np.concatenate([t[p[k]] for t, p in zip(treated, picks_t, strict=True)]),
            np.concatenate([c[p[k]] for c, p in zip(control, picks_c, strict=True)]),
        )
        for k in range(30)
    ]
    assert design.observed(taken) == pytest.approx(float(np.median(d)), rel=1e-9)


def _draw_d_by_loop(design, pools, treated_sizes, orders, normalise):
    """Each draw's ``statistics.cohen_d`` on the two sides it takes, labelling by labelling:
    the loop the balanced engine's matrix products stand for."""
    picks_t, picks_c = design.draws(np.random.default_rng(0))
    n_draws = max(len(p) for p in (*picks_t, *picks_c))
    found = np.full((len(orders[0]), n_draws), np.nan)
    for row in range(len(orders[0])):
        shuffled = [pool[order[row]] for pool, order in zip(pools, orders, strict=True)]
        if normalise:
            shuffled = [v / v[n:].mean() for v, n in zip(shuffled, treated_sizes, strict=True)]
        for k in range(n_draws):
            sides = [
                np.concatenate(
                    [part[p[min(k, len(p) - 1)]] for part, p in zip(parts, picks, strict=True)]
                )
                for parts, picks in (
                    ([v[:n] for v, n in zip(shuffled, treated_sizes, strict=True)], picks_t),
                    ([v[n:] for v, n in zip(shuffled, treated_sizes, strict=True)], picks_c),
                )
            ]
            found[row, k] = cohen_d(*sides)
    return found


# Unequal repeats, near-constant or constant values, and observations far from the rest that a
# draw may leave out (ChatGPT review bj): each draw's zero spread must be judged on the two
# sides it takes, as ``cohen_d`` judges them, not on every observation of the test.
_NEAR = np.random.default_rng(4)
_NEAR_CONSTANT = {
    # spread 3e-12 of a level of 1: not zero for cohen_d; outliers of both signs left out by
    # most draws raised the mean absolute value of the whole test about 80 times
    "near constant, outliers": (
        [
            np.r_[1 + 3e-12 * _NEAR.normal(size=14), 1001.0, -999.0],
            1 + 3e-12 * _NEAR.normal(size=9),
        ],
        [1 + 3e-12 * _NEAR.normal(size=10), 1 + 3e-12 * _NEAR.normal(size=8)],
        (False,),
    ),
    # normalised: each repeat over its control mean, spread 5e-12, an outlier left out
    "near constant, normalised": (
        [np.r_[1 + 5e-12 * _NEAR.normal(size=14), 900.0], 1 + 5e-12 * _NEAR.normal(size=9)],
        [1 + 5e-12 * _NEAR.normal(size=10), 1 + 5e-12 * _NEAR.normal(size=8)],
        (True,),
    ),
    # a count mostly 0: draws without the counts have no spread, whatever shift the counts set
    "zeros, outliers": (
        [np.r_[np.zeros(10), 3.0, 5.0], np.zeros(8), np.r_[np.zeros(9), 7.0]],
        [np.r_[np.zeros(9), 4.0], np.zeros(7), np.zeros(11)],
        (False,),
    ),
    "constant 0.1, outliers": (
        [np.r_[np.full(10, 0.1), 50.0, 60.0], np.full(8, 0.1), np.r_[np.full(9, 0.1), 70.0]],
        [np.r_[np.full(9, 0.1), 40.0], np.full(7, 0.1), np.full(11, 0.1)],
        (False, True),
    ),
    "two constants, outliers": (
        [np.r_[np.full(10, 1.0), 1000.0, 1200.0], np.full(8, 1.0)],
        [np.full(9, 2.0), np.full(7, 2.0)],
        (False, True),
    ),
}


@pytest.mark.parametrize("name", _NEAR_CONSTANT)
def test_each_balanced_draw_judges_zero_spread_on_its_own_sides(name):
    treated, control, versions = _NEAR_CONSTANT[name]
    pools = [np.concatenate([t, c]) for t, c in zip(treated, control, strict=True)]
    sizes = [len(t) for t in treated]
    for normalise in versions:
        design, taken = BalancedDesign.of(pools, sizes, 40, np.random.default_rng(0), normalise)
        shuffled = design.labellings(30, np.random.default_rng(1))
        orders = [
            np.concatenate([np.arange(len(p))[None, :], o])
            for p, o in zip(pools, shuffled, strict=True)
        ]
        found = np.broadcast_to(design.draw_d(orders, taken), (31, 40))
        expected = _draw_d_by_loop(design, pools, sizes, orders, normalise)
        np.testing.assert_array_equal(np.isnan(found), np.isnan(expected))
        # the d itself of a spread of 1e-12 of the level is as precise as the sums allow
        finite = np.isfinite(expected)
        np.testing.assert_allclose(found[finite], expected[finite], rtol=1e-6, atol=1e-3)


def test_a_constant_feature_gets_no_balanced_p():
    treated, control = [np.full(6, 0.1), np.full(6, 0.1)], [np.full(5, 0.1), np.full(5, 0.1)]
    d, p = balanced_draws(treated, control, np.random.default_rng(0))[:2]
    assert np.isnan(d) and np.isnan(p)


def test_ordinary_data_keep_their_p_values():
    """Pinned before the engines shared ``_null_counts`` (same data, same seeds): sharing
    the zero-spread and tie rules moves no p of ordinary data."""
    rng = np.random.default_rng(1)
    t = [[rng.normal(100.5, 1, 12) for _ in range(3)] for _ in range(4)]
    c = [[rng.normal(100.0, 1, 12) for _ in range(3)] for _ in range(5)]
    assert permutation_p(t, c, True, 999, np.random.default_rng(0)) == 0.007936507936507936
    assert permutation_p(t, c, False, 499, np.random.default_rng(0)) == 0.002
    for seed, expected in ((1, (0.1813890235183773, 0.383)), (2, (0.36901097622792184, 0.059))):
        rng = np.random.default_rng(seed)
        treated, control = rng.normal(50.3, 2, 60), rng.normal(50, 2, 45)
        assert cell_randomization(treated, control, 999, np.random.default_rng(0)) == expected
    pinned = {
        (1, False): (0.5770498851690091, 0.009),
        (1, True): (0.580695549351335, 0.009),
        (2, False): (0.43995946709466316, 0.051),
        (2, True): (0.4512641456753042, 0.044),
    }
    for (seed, normalise), (d, p) in pinned.items():
        rng = np.random.default_rng(seed)
        treated = [rng.normal(10.4, 1, n) for n in (12, 20, 15)]
        control = [rng.normal(10, 1, n) for n in (14, 9, 18)]
        found = balanced_draws(treated, control, np.random.default_rng(0), normalise)[:2]
        assert found[0] == pytest.approx(d, rel=1e-12) and found[1] == p


def test_the_shared_rules():
    # An undefined SD is a numerical failure, never zero spread (ChatGPT review bs).
    assert list(_null_counts.zero_spread(np.array([0.0, 1e-17, 1e-3, np.nan]), 0.1)) == [
        True,
        True,
        False,
        False,
    ]
    d = _null_counts.separations(np.array([0.2, 1e-18, 0.2]), np.array([0.0, 0.0, 0.04]), 0.2)
    assert np.isinf(d[0]) and np.isnan(d[1]) and d[2] == pytest.approx(1.0)
    # An undefined pooled variance (inf - inf) is an undefined |d|, never a perfect separation.
    assert np.isnan(_null_counts.separations(np.array([0.2]), np.array([np.nan]), 0.2)[0])
    assert monte_carlo_p(4, 999) == 0.005


def test_the_kept_0_2_0_floor_refuses_a_draw_cohen_d_defines():
    """Pinned as it is (ChatGPT review bl, D3; a stable fallback is #677): the single draw of
    every observation equals ``cohen_d`` only above the 0.2.0 variance floor. These sides have
    a pooled SD of about 7e-9, far above ``spread_is_zero``'s rule, and a pooled variance
    below the floor, so the balanced test gives no d where ``cohen_d`` gives one."""
    treated, control = np.array([0.0, 1e-8]), np.array([1.0, 1.0 + 1e-8])
    assert np.isfinite(cohen_d(treated, control))
    d, p = balanced_draws([treated], [control], np.random.default_rng(0))[:2]
    assert np.isnan(d) and np.isnan(p)


# --- The exact p by rational enumeration (``_helpers_exact_p``) ------------------------------


def test_the_exact_reference_enumerates_with_exact_ties():
    # three distinct field means a side: only the observed assignment and its mirror
    row = exact_row(
        [Fraction(0), Fraction(1, 10), Fraction(2, 10)], [Fraction(10), Fraction(11), Fraction(12)]
    )
    assert row["total"] == 20 and row["extreme_exact"] == 2 and row["p_exact"] == 0.1
    # every field mean equal: no test (the flat feature)
    assert exact_row([Fraction(1)] * 3, [Fraction(1)] * 3) is None


def test_the_allowance_boundary_is_decided_exactly():
    observed = Fraction(9, 4)  # |d| = 3/2
    limit = Fraction(3, 2) * (1 - TIE_RELATIVE) - TIE_ABSOLUTE
    assert at_least_within_allowance(limit**2, observed)
    below = limit**2 - Fraction(1, 10**60)
    assert not at_least_within_allowance(below, observed)
    assert at_least_within_allowance(observed, observed)
    # An observed |d| inside the allowance of 0: everything counts.
    assert at_least_within_allowance(Fraction(0), Fraction(1, 10**30))


# Fields of 8 (or 4, 8 and 20) cells at offsets of 1, 1e3 and 1e6 with a spread of 3e-12 of the
# level: the rows whose p an absolute tie rule alone gave wrong (issue #678 among them).
NEAR_CONSTANT_ROWS = [
    ("offsets", "near_1e6_effect", "r2"),
    ("offsets", "near_1e6_effect", "r3"),
    ("offsets", "near_1e3", "r2"),
    ("near_constant", "near", "r2"),
    ("near_constant", "near", "r3"),
    ("outliers", "near", "r1"),
    ("outliers", "near", "r2"),
]


@pytest.mark.parametrize(("name", "feature", "repeat"), NEAR_CONSTANT_ROWS)
def test_multi_observation_fields_at_their_offsets_give_the_exact_p(name, feature, repeat):
    objects = NEAR_CONSTANT_TABLES[name]()
    exact = exact_row(
        exact_field_means(objects, feature, "drug", repeat),
        exact_field_means(objects, feature, "ctrl", repeat),
    )
    fields = ["condition", "biological_repeat", "repeat_group", "position_id"]
    tests = feature_ranking(
        objects,
        objects[fields].drop_duplicates().reset_index(drop=True),
        features=[feature],
        n_permutations=499,
        fields_independent=True,
        control={"condition": "ctrl"},
        observation_unit="cell",
        random_state=0,
    ).tests.set_index("biological_repeat")
    assert bool(tests.loc[repeat, "p_exact"])
    assert tests.loc[repeat, "p_value"] == exact["p_allowance"] == exact["p_exact"]
