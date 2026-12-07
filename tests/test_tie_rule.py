"""The tie rule of the three |d| randomization engines (``_null_counts.count_extreme``), in d
units: a shuffled |d| counts as extreme when it is at least ``observed - (1e-12 + 1e-12 *
observed)`` (ChatGPT review bl, D4). It has no factor for the values' offset: each engine
computes the observed statistic with the arithmetic of its shuffles (values centred once), so
a positive affine translation of non-degenerate data keeps every p here, and an exact zero |d|
ties an observed |d| that is rounding noise of zero. That shared arithmetic path is not a
bound on its error: where the fast sums cancel a nearly perfect separation, the engines score
every labelling directly (``tests/test_numerical_resolution.py``, review bo). Each test runs
every engine: the field-level test (``_units.permutation_p``: ``condition_contrast``,
``feature_ranking``), the cell-level test (``contrast_cells.cell_randomization``) and the
balanced test (``contrast_cells.balanced_draws``), the last two also through
``feature_discovery``."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import _null_counts, feature_discovery, feature_ranking
from morphocoverage.sampling_unit._units import permutation_p, smallest_p
from morphocoverage.sampling_unit.contrast_cells import balanced_draws, cell_randomization
from morphocoverage.statistics import cohen_d


def test_the_allowance_is_absolute_and_relative_in_d_units():
    count = _null_counts.count_extreme
    # observed 1: the allowance is 2e-12
    statistic = np.array([1.0, 1.0 - 1e-15, 1.0 - 1.5e-12, 1.0 - 3e-12, 0.9, np.inf, np.nan])
    assert count(statistic, 1.0) == 4
    assert count(statistic, 1.0, undefined_extreme=True) == 5
    # observed rounding noise of 0: a shuffled 0 is a tie (0.2.0's absolute 1e-12 did so; a
    # purely relative allowance did not, and could lower p)
    assert count(np.array([0.0, 1e-15, 5e-13, 2e-12]), 1e-15) == 4
    assert count(np.array([0.0, 0.0]), 0.0) == 2
    # a large observed |d|: relative
    assert count(np.array([1e6 - 5e-7, 1e6 - 2e-6]), 1e6) == 1
    # a perfect separation counts only a perfect separation
    assert count(np.array([1.0, 1e300, np.inf, np.nan]), np.inf) == 1
    assert count(np.array([np.nan]), np.inf, undefined_extreme=True) == 1
    # no factor for the values' offset: the rule does not read the values at all
    assert not hasattr(_null_counts, "tie_tolerance")
    assert (_null_counts.TIE_ABSOLUTE, _null_counts.TIE_RELATIVE) == (1e-12, 1e-12)


# Sides with the same values in another order: their means differ by rounding only, so the
# observed |d| is noise of about 1e-16, and some shuffles give a |d| of exactly 0.
_NOISE_T, _NOISE_C = np.array([0.2, 0.1, 0.4, 0.7]), np.array([0.7, 0.3, 0.1, 0.3])
_NOISE_FIELDS = [0.2, 0.1, 0.7], [0.1, 0.7, 0.2]


def _fields(values: list[float]) -> list[list[np.ndarray]]:
    """One technical repeat whose fields hold one observation each."""
    return [[np.array([v]) for v in values]]


def _near_zero_ps() -> dict[str, float]:
    t, c = _NOISE_FIELDS
    return {
        "cell": cell_randomization(_NOISE_T, _NOISE_C, 999, np.random.default_rng(0))[1],
        "balanced": balanced_draws(
            [_NOISE_T, _NOISE_T[::-1]], [_NOISE_C, _NOISE_C[::-1]], np.random.default_rng(0)
        )[1],
        "field": permutation_p(_fields(t), _fields(c), False, 999, np.random.default_rng(0)),
    }


def test_a_near_zero_observed_d_ties_the_exact_zero_shuffles(monkeypatch):
    d = cohen_d(_NOISE_T, _NOISE_C)
    assert d != 0 and abs(d) < 1e-15
    # every shuffle is at least as extreme as rounding noise of 0: p is 1 in every engine
    assert _near_zero_ps() == {"cell": 1.0, "balanced": 1.0, "field": 1.0}
    # without the absolute part (a purely relative allowance) the shuffles of exactly 0 were
    # not counted, and p fell below 1
    monkeypatch.setattr(_null_counts, "TIE_ABSOLUTE", 0.0)
    lowered = _near_zero_ps()
    assert lowered["cell"] < 1 and lowered["field"] < 1


def _exact_d2(first: list[Fraction], second: list[Fraction]) -> Fraction | float:
    """Cohen's d squared in exact arithmetic: ``inf`` for a perfect separation, NaN for equal
    means without spread."""
    n1, n2 = len(first), len(second)
    m1, m2 = sum(first) / n1, sum(second) / n2
    squares = sum((v - m1) ** 2 for v in first) + sum((v - m2) ** 2 for v in second)
    if squares == 0:
        return float("inf") if m1 != m2 else float("nan")
    return (m1 - m2) ** 2 / (squares / (n1 + n2 - 2))


def _undefined(value: Fraction | float) -> bool:
    return isinstance(value, float) and np.isnan(value)


def _at_least(statistic: Fraction | float, observed: Fraction | float) -> bool:
    if _undefined(statistic):  # never extreme
        return False
    return statistic == float("inf") or (observed != float("inf") and statistic >= observed)


_DISCRETE = [
    ([0, 1, 1, 2, 0, 3], [1, 0, 0, 1, 0, 1]),
    ([2, 2, 3, 2, 4], [2, 2, 2, 1, 2, 2]),
    ([0, 0, 0, 5, 0], [0, 0, 0, 0, 0, 0]),
    ([1, 1, 2, 2], [1, 1, 2, 2]),
    ([3, 4, 3, 4, 5, 3], [4, 3, 4, 3]),
]


@pytest.mark.parametrize("treated, control", _DISCRETE)
def test_discrete_field_level_enumerations_are_exact(treated, control):
    """Few-valued field means, every assignment enumerated: the p is the share of assignments
    whose exact |d| reaches the observed one, ties exact."""
    values = [Fraction(v) for v in treated + control]
    n, n_t = len(values), len(treated)
    observed = _exact_d2(values[:n_t], values[n_t:])
    chosen = list(combinations(range(n), n_t))
    hits = 0
    for inside in chosen:
        first = [values[i] for i in inside]
        second = [values[i] for i in range(n) if i not in inside]
        hits += _at_least(_exact_d2(first, second), observed)
    floor = smallest_p(n_t, n - n_t)
    expected = 1.0 if _undefined(observed) else max(hits / len(chosen), floor)
    t, c = [float(v) for v in treated], [float(v) for v in control]
    assert permutation_p(_fields(t), _fields(c), False, 999, np.random.default_rng(0)) == expected


@pytest.mark.parametrize("seed", range(4))
def test_discrete_cell_level_counts_match_exact_arithmetic(seed):
    """Poisson counts, the engine's own labellings recomputed in exact arithmetic: the count
    of extreme shuffles, and so the p, is that of exact ties."""
    rng = np.random.default_rng(seed)
    treated = rng.poisson(1.2, 14).astype(float)
    control = rng.poisson(0.8, 11).astype(float)
    assert np.isfinite(cohen_d(treated, control))
    n_permutations = 499
    keys = np.random.default_rng(seed).random((n_permutations, 25))
    sides = np.argpartition(keys, 13, axis=1)[:, :14]
    values = [Fraction(v) for v in np.concatenate([treated, control])]
    observed = _exact_d2(values[:14], values[14:])
    hits = 0
    for side in sides:
        inside = set(side.tolist())
        first = [values[i] for i in inside]
        second = [values[i] for i in range(25) if i not in inside]
        hits += _at_least(_exact_d2(first, second), observed)
    p = cell_randomization(treated, control, n_permutations, np.random.default_rng(seed))[1]
    assert p == (hits + 1) / (n_permutations + 1)


def _sides(seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    treated = [rng.normal(0.35, 1.0, n) for n in (12, 20, 15)]
    control = [rng.normal(0.0, 1.2, n) for n in (14, 9, 18)]
    return treated, control


def _ps(treated: list[np.ndarray], control: list[np.ndarray], normalise: bool) -> list[float]:
    """The p of every engine on one dataset (the field-level test reading each observation as
    a field, Monte Carlo and, on four fields a side, enumerated with its mirrors)."""
    t_all, c_all = np.concatenate(treated), np.concatenate(control)
    ps = [balanced_draws(treated, control, np.random.default_rng(1), normalise)[1]]
    if normalise:
        return ps
    ps.append(cell_randomization(t_all, c_all, 499, np.random.default_rng(1))[1])
    t_units = [[np.array([v]) for v in t] for t in treated]
    c_units = [[np.array([v]) for v in c] for c in control]
    for by_unit in (True, False):
        ps.append(permutation_p(t_units, c_units, by_unit, 499, np.random.default_rng(1)))
    ps.append(
        permutation_p(_fields(t_all[:4]), _fields(c_all[:4]), False, 999, np.random.default_rng(1))
    )
    return ps


# (scale, shift): positive affine maps, large offsets among them
_AFFINE = [(1.0, 1e3), (1.0, 1e6), (1.0, 1e8), (3.7, -50.0), (0.01, 1e4), (250.0, 7.0)]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("scale, shift", _AFFINE)
def test_a_positive_affine_translation_keeps_every_p(seed, scale, shift):
    """Non-degenerate data: the p of every engine is the same on ``scale * x + shift`` as on
    ``x``. The earlier allowance grew with the offset in units of the spread (1e-4 of |d| at an
    offset of 1e8), so it counted more shuffles as ties the larger the offset."""
    treated, control = _sides(seed)
    moved_t = [scale * t + shift for t in treated]
    moved_c = [scale * c + shift for c in control]
    assert _ps(moved_t, moved_c, False) == _ps(treated, control, False)


@pytest.mark.parametrize("scale", [0.01, 3.7, 1e4])
def test_the_normalised_balanced_test_keeps_its_p_under_a_scale(scale):
    """Normalised values are each repeat over its control's mean: a scale leaves them, a shift
    does not (so only a scale is tested)."""
    treated, control = _sides(5)
    treated, control = [t + 10 for t in treated], [c + 10 for c in control]
    moved = [scale * t for t in treated], [scale * c for c in control]
    assert _ps(*moved, True) == _ps(treated, control, True)


@pytest.mark.parametrize("seed", range(4))
def test_near_constant_unequal_repeats_read_as_their_exact_departure_from_the_level(seed):
    """Values of 1 with a spread of 2e-11 in unequal repeats (the ``near_1e_12`` shape): the p
    of every engine is that of ``x - 1``, which floating point computes exactly here. The
    earlier allowance scaled 1e-12 by the level over the spread, a twentieth of |d|."""
    rng = np.random.default_rng(seed)
    treated = [1 + 2e-11 * rng.normal(0.4, 1, n) for n in (12, 20, 15)]
    control = [1 + 2e-11 * rng.normal(0.0, 1, n) for n in (14, 9, 18)]
    departures = [t - 1 for t in treated], [c - 1 for c in control]
    assert _ps(treated, control, False) == _ps(*departures, False)


def _table(cells: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three repeats of 5 fields a side, ``cells[repeat]`` observations a field."""
    rows = []
    rng = np.random.default_rng(11)
    for repeat, n in cells.items():
        for condition in ("ctrl", "drug"):
            for field in range(5):
                rows.append(
                    pd.DataFrame(
                        {
                            "condition": condition,
                            "biological_repeat": repeat,
                            "repeat_group": repeat,
                            "position_id": f"{condition}-{repeat}-{field}",
                            "noise": rng.normal(0.3 if condition == "drug" else 0.0, 1, n),
                        }
                    )
                )
    objects = pd.concat(rows, ignore_index=True)
    fovs = objects[["condition", "biological_repeat", "repeat_group", "position_id"]]
    return objects, fovs.drop_duplicates().reset_index(drop=True)


_UNBALANCED = {"r1": 4, "r2": 7, "r3": 15}
_BALANCED = {"r1": 7, "r2": 7, "r3": 7}


def _routes(transform, cells: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``feature_discovery``'s tests (cell-level, balanced when the repeats are unbalanced)
    and ``feature_ranking``'s (field-level, fields shuffled) on ``transform(10 + noise)``."""
    objects, fovs = _table(cells)
    objects["a"] = transform(10 + objects["noise"])
    common = {"control": {"condition": "ctrl"}, "observation_unit": "cell", "random_state": 0}
    found = feature_discovery(objects, fovs, features=["a"], n_permutations=199, **common).tests
    ranked = feature_ranking(
        objects, fovs, features=["a"], n_permutations=199, fields_independent=True, **common
    ).tests
    found = found[["p_cells", "q_cells", "passes", "balanced", "normalised"]]
    ranked = ranked[["p_value", "q_value", "passes_gate"]]
    assert found["p_cells"].notna().all() and ranked["p_value"].notna().all()
    return found, ranked


@pytest.mark.parametrize("cells", [_UNBALANCED, _BALANCED])
@pytest.mark.parametrize("scale", [1e-3, 37.0])
def test_feature_discovery_and_ranking_keep_their_p_under_a_scale(scale, cells):
    """The routes: discovery's cell-level and balanced tests (raw or normalised) and the
    ranking's field-level test give the same p, q and gate on ``scale * x``."""
    moved, same = _routes(lambda x: scale * x, cells), _routes(lambda x: x, cells)
    for found, expected in zip(moved, same, strict=True):
        pd.testing.assert_frame_equal(found, expected)
    assert same[0]["balanced"].all() == (cells is _UNBALANCED)


def test_the_ranking_keeps_its_p_under_a_large_offset():
    moved, same = _routes(lambda x: x + 1e6, _UNBALANCED), _routes(lambda x: x, _UNBALANCED)
    pd.testing.assert_frame_equal(moved[1], same[1])
