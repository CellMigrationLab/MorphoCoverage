"""The cell-level tests computed at once (2026-10-05): the same d and p as the loops they
replaced, kept below as the reference, and the same feature discovery for every ``n_jobs``.

The balanced test (#89) took 35 minutes of the idr0028 report on one CPU: a copy of every
draw for every labelling. ``sampling_unit._balanced`` computes every labelling's statistic
by matrix products from the same random keys, and ``cell_randomization`` finds each
labelling's treated side by a partition instead of a sort, from the same keys.
"""

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit import (
    _balanced,
    _cell_sums,
    _discovery_tests,
    contrast_cells,
    feature_discovery,
)
from morphocoverage.sampling_unit._cell_sums import cell_test, cell_tests
from morphocoverage.sampling_unit.contrast_cells import (
    balanced_draws,
    cell_randomization,
    provided_sides,
    trusted_test,
)
from morphocoverage.statistics import cohen_d

# The reference: the loops of commit d080bcc, before the change.


def _old_cell_randomization(treated, control, n_permutations, rng):
    d = cohen_d(treated, control)
    if not np.isfinite(d):
        return float(d), np.nan
    pooled = np.concatenate([treated, control])
    n = len(treated)
    extreme = 0
    for start in range(0, n_permutations, 256):
        block = min(256, n_permutations - start)
        shuffled = pooled[np.argsort(rng.random((block, len(pooled))), axis=1)]
        a, b = shuffled[:, :n], shuffled[:, n:]
        pooled_var = ((n - 1) * a.var(axis=1, ddof=1) + (len(b[0]) - 1) * b.var(axis=1, ddof=1)) / (
            len(pooled) - 2
        )
        null = np.abs(a.mean(axis=1) - b.mean(axis=1)) / np.sqrt(pooled_var)
        extreme += int(np.sum(null >= abs(d) - 1e-12))
    return float(d), (extreme + 1) / (n_permutations + 1)


def _old_picks(sizes, keep, draws, rng):
    if all(n == keep for n in sizes):
        return [np.arange(n)[None, :] for n in sizes]
    return [np.argsort(rng.random((draws, n)), axis=1)[:, :keep] for n in sizes]


def _old_median_d(pools, treated_sizes, picks, normalise, orders):
    treated, control = [], []
    for index, (pool, n_t) in enumerate(zip(pools, treated_sizes, strict=True)):
        labelled = pool[None, :] if orders is None else pool[orders[index]]
        mine, theirs = labelled[:, :n_t], labelled[:, n_t:]
        if normalise:
            mean = theirs.mean(axis=1, keepdims=True)
            mine, theirs = mine / mean, theirs / mean
        treated.append(mine[:, picks[0][index]])
        control.append(theirs[:, picks[1][index]])
    a, b = np.concatenate(treated, axis=2), np.concatenate(control, axis=2)
    n_a, n_b = a.shape[2], b.shape[2]
    pooled = ((n_a - 1) * a.var(axis=2, ddof=1) + (n_b - 1) * b.var(axis=2, ddof=1)) / (
        n_a + n_b - 2
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(pooled > 0, (a.mean(axis=2) - b.mean(axis=2)) / np.sqrt(pooled), np.nan)
    finite = np.isfinite(d).any(axis=1)
    median = np.full(len(d), np.nan)
    median[finite] = np.nanmedian(d[finite], axis=1)
    return median


def _old_balanced_p(pools, treated_sizes, picks, normalise, observed, n_permutations, rng):
    if not np.isfinite(observed):
        return np.nan
    width = sum(len(pool) for pool in pools) * max(len(picks[0][0]), len(picks[1][0]))
    block = max(1, min(n_permutations, 4_000_000 // width))
    extreme = 0
    for start in range(0, n_permutations, block):
        count = min(block, n_permutations - start)
        orders = [np.argsort(rng.random((count, len(pool))), axis=1) for pool in pools]
        null = _old_median_d(pools, treated_sizes, picks, normalise, orders)
        extreme += int(np.sum(~(np.abs(null) < abs(observed) - 1e-12)))
    return (extreme + 1) / (n_permutations + 1)


def _old_balanced_draws(treated, control, rng, normalise, draws, n_permutations):
    per_t, per_c = min(len(t) for t in treated), min(len(c) for c in control)
    if per_t < 2 or per_c < 2:
        return np.nan, np.nan, per_t, per_c
    pools = [np.concatenate([t, c]) for t, c in zip(treated, control, strict=True)]
    sizes = [len(t) for t in treated]
    picks = (
        _old_picks(sizes, per_t, draws, rng),
        _old_picks([len(c) for c in control], per_c, draws, rng),
    )
    observed = float(_old_median_d(pools, sizes, picks, normalise, None)[0])

    p = _old_balanced_p(pools, sizes, picks, normalise, observed, n_permutations, rng)
    return observed, p, per_t, per_c


# Treated and control observations per repeat, the level and the effect: unbalanced, a side
# drawn whole, both whole (a stratified permutation test), one repeat, a level far from 0,
# and repeats large enough that the earlier loop drew its keys in several blocks.
DESIGNS = {
    "unbalanced": ((36, 12, 12), (20, 20, 20), 10.0, 0.4),
    "treated whole": ((15, 15), (20, 31), 5.0, 0.8),
    "both whole": ((10, 10, 10), (12, 12, 12), 3.0, 0.0),
    "one repeat": ((40,), (25,), 8.0, 1.5),
    "far from 0": ((30, 18), (22, 26), 1000.0, 0.05),
    "several blocks": ((900, 600), (300, 200), 50.0, 0.1),
}


def _sides(design, seed):
    treated_sizes, control_sizes, level, effect = design
    rng = np.random.default_rng(seed)
    gains = np.exp(rng.normal(0, 0.2, len(treated_sizes)))
    treated = [g * (level + effect + rng.normal(0, 1, n)) for g, n in zip(gains, treated_sizes)]
    control = [g * (level + rng.normal(0, 1, n)) for g, n in zip(gains, control_sizes)]
    return treated, control


@pytest.mark.parametrize("name", DESIGNS)
@pytest.mark.parametrize("normalise", [False, True])
def test_the_balanced_test_gives_the_loops_d_and_p(name, normalise, monkeypatch):
    """Same d within 1e-12, same p, given the same generator; with few values a block
    the labellings come in several blocks."""
    draws = 100 if name == "several blocks" else 20
    monkeypatch.setattr(contrast_cells, "BALANCED_DRAWS", draws)
    monkeypatch.setattr(contrast_cells, "BALANCED_PERMUTATIONS", 199)
    if name == "several blocks":
        monkeypatch.setattr(_balanced, "_VALUES_PER_BLOCK", 50_000)
    treated, control = _sides(DESIGNS[name], 3)
    old = _old_balanced_draws(treated, control, np.random.default_rng(5), normalise, draws, 199)
    new = balanced_draws(treated, control, np.random.default_rng(5), normalise)
    assert new[0] == pytest.approx(old[0], abs=1e-12)
    assert new[1:] == old[1:]


@pytest.mark.parametrize("seed", range(12))
def test_the_cell_randomization_gives_the_loops_p(seed):
    """Same d and p, given the same generator: either side the smaller, several blocks of
    labellings, and values with ties (a statistic equal to the observed one counts)."""
    rng = np.random.default_rng(seed)
    n_t, n_c = (int(n) for n in rng.integers(2, 1500, 2))
    treated = 100 + rng.normal(0.2, 1, n_t)
    control = 100 + rng.normal(0, 1, n_c)
    if seed % 3 == 0:
        treated, control = np.round(treated), np.round(control)
    shuffles = 2999 if seed % 2 else 99
    old = _old_cell_randomization(treated, control, shuffles, np.random.default_rng(seed))
    assert cell_randomization(treated, control, shuffles, np.random.default_rng(seed)) == old


def test_the_discovery_is_the_same_for_every_n_jobs():
    """The features are tested in worker processes, each test seeded from its feature and
    condition (60 tests)."""
    rng = np.random.default_rng(1)
    rows = [
        {
            "condition": condition,
            "biological_repeat": f"r{repeat}",
            "repeat_group": f"r{repeat}",
            "effect": effect,
        }
        for repeat in range(3)
        for condition, effect in (("ctrl", 0.0), ("drug", 1.0))
        for _ in range(120 if repeat == 0 else 30)
    ]
    objects = pd.DataFrame(rows)
    objects["position_id"] = [f"field{i}" for i in range(len(objects))]
    objects["area"] = 10 + objects.pop("effect") + rng.normal(0, 1, len(objects))
    features = ["area", *(f"null{i}" for i in range(59))]
    objects = objects.assign(**{name: rng.normal(5, 1, len(objects)) for name in features[1:]})
    fovs = objects[["condition", "biological_repeat", "position_id"]]
    runs = [
        feature_discovery(
            objects,
            fovs,
            features=features,
            control={"condition": "ctrl"},
            n_permutations=99,
            observation_unit="cell",
            n_jobs=n_jobs,
        ).tests
        for n_jobs in (1, 2)
    ]
    pd.testing.assert_frame_equal(*runs)
    assert runs[0]["balanced"].all() and set(runs[0]["permutations"]) == {999}


def _repeats(values):
    return {repeat: np.asarray(x, float) for repeat, x in values.items()}


@pytest.mark.parametrize(
    "case",
    [
        # Unbalanced: the balanced test decides, the test as provided is skipped.
        "balanced",
        # The balanced repeats hold one value, so the balanced test gives no p: the test as
        # provided, which keeps the sparse repeat r3, decides, from the generator as it was.
        "balanced without a p",
    ],
)
def test_the_trusted_test_is_the_test_it_reads(case):
    """``trusted_test`` skips the keys of the test as provided when the balanced test gives
    the p it reads; both p-values are those of the two tests drawn in turn."""
    rng = np.random.default_rng(4)
    if case == "balanced":
        by_t = _repeats({"r1": 10 + rng.normal(0.5, 1, 60), "r2": 10 + rng.normal(0.5, 1, 20)})
        by_c = _repeats({"r1": 10 + rng.normal(0, 1, 25), "r2": 10 + rng.normal(0, 1, 30)})
        kept = ["r1", "r2"]
    else:
        by_t = _repeats({"r1": [1.0] * 20, "r2": [1.0] * 12, "r3": [2.0, 3.0, 4.0]})
        by_c = _repeats({"r1": [1.0] * 20, "r2": [1.0] * 12, "r3": [1.0, 1.5, 2.0]})
        kept = ["r1", "r2"]
    test = contrast_cells.trusted_test(by_t, by_c, by_c, 499, np.random.default_rng(8))
    d, p, d_bal, p_bal, *_ = contrast_cells._tests(
        by_t, by_c, by_c, kept, True, 499, np.random.default_rng(8)
    )
    assert test["normalised"] and test["balanced"] == (case == "balanced")
    expected = (d_bal, p_bal) if case == "balanced" else (d, p)
    assert (test["d"], test["p"]) == expected and np.isfinite(test["p"])


def test_cohen_d_is_the_plain_formula_bit_for_bit():
    # Its mean and variance are taken in one pass, for the resampling of “Did I image enough?”:
    # the same digits as numpy's own mean and var, on small, large and close values.
    rng = np.random.default_rng(3)
    for k in range(300):
        scale, shift = [(1.0, 0.0), (1e6, 3.0), (1e-9, 0.0), (1e-3, 1e4)][k % 4]
        first = shift + scale * rng.normal(size=rng.integers(2, 300))
        second = shift + scale * rng.normal(0.3, size=rng.integers(2, 300))
        n1, n2 = len(first), len(second)
        pooled = ((n1 - 1) * first.var(ddof=1) + (n2 - 1) * second.var(ddof=1)) / (n1 + n2 - 2)
        assert cohen_d(first, second) == (first.mean() - second.mean()) / np.sqrt(pooled)
    assert np.isnan(cohen_d(np.full(5, 0.1), np.full(4, 0.1)))
    assert np.isnan(cohen_d(np.array([1.0, np.nan]), np.array([1.0, 2.0])))


@pytest.mark.parametrize("normalise", [False, True])
@pytest.mark.parametrize("flat", [False, True])
def test_the_scale_of_a_draw_is_read_only_where_it_can_matter(normalise, flat, monkeypatch):
    """A draw's spread is judged against its mean absolute value: worked out only when some SD
    is not far above the largest value's tolerance, with the same d either way."""
    rng = np.random.default_rng(3)
    pools = [rng.normal(0.5, 0.0 if flat else 0.1, 40 + n) for n in (12, 15)]
    design, taken = _balanced.BalancedDesign.of(pools, [12, 15], 20, rng, normalise)
    orders = design.labellings(30, rng)
    read = []
    whole = _balanced.BalancedDesign._magnitude
    monkeypatch.setattr(
        _balanced.BalancedDesign, "_magnitude", lambda *a: read.append(1) or whole(*a)
    )
    d = design.draw_d(orders, taken)
    assert bool(read) == flat and np.isnan(d).all() == flat
    monkeypatch.setattr(_balanced, "RELATIVE_TOLERANCE", np.inf)  # always worked out
    np.testing.assert_array_equal(design.draw_d(orders, taken), d)
    assert read


def _hard_values(kind: int, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Values that the fast sums find hard: ties, no spread, sides apart, far from zero."""
    values = rng.normal(size=shape)
    half = shape[0] // 2
    if kind == 1:
        values = np.round(values)
    if kind == 2:
        values[:half], values[half:] = 1, 2
    if kind == 3:
        values[:] = 5
    if kind == 4:
        values += 1e9
    if kind == 5:
        values[:half] += 40
    if kind == 6:
        values = values * 1e-9
        values[:half] += 1
    if kind == 7:
        values = values * 10.0 ** rng.integers(-200, 200, shape[1])
    return values


@pytest.mark.parametrize("keys_at_once", [2_000_000, 48 * 100])
@pytest.mark.parametrize("treated", [5, 24, 43])
def test_every_shuffle_of_every_block_is_counted(monkeypatch, treated, keys_at_once):
    """Against the loop kept above: 499 shuffles in one block, and in five."""
    monkeypatch.setattr(_cell_sums, "_KEYS_AT_ONCE", keys_at_once)
    values = np.random.default_rng(treated).normal(size=(48, 4))
    values[:treated] += [0, 0.3, 0.6, 2]
    together = cell_tests(values[:treated], values[treated:], 499, np.random.default_rng(3))
    for column, test in zip(values.T, together, strict=True):
        sides = column[:treated], column[treated:]
        assert test[:2] == _old_cell_randomization(*sides, 499, np.random.default_rng(3))


@pytest.mark.parametrize("kind", range(8))
@pytest.mark.parametrize("treated", [5, 24, 43])
def test_tests_made_together_are_the_single_test_with_the_same_shuffles(kind, treated):
    """Only the draw is shared (owner, 1 January 2027): d, p and status are those of one test."""
    values = _hard_values(kind, (48, 4), np.random.default_rng([kind, treated]))
    sides = values[:treated], values[treated:]
    together = cell_tests(*sides, 499, np.random.default_rng(3))
    for column, test in enumerate(together):
        single = cell_test(*(side[:, column] for side in sides), 499, np.random.default_rng(3))
        assert np.array_equal(test, single, equal_nan=True)


def test_tests_made_together_refuse_missing_values():
    with pytest.raises(ValueError, match="finite"):
        cell_tests(np.array([[1.0], [np.nan]]), np.ones((3, 1)), 9, np.random.default_rng(0))


def test_a_feature_has_the_same_p_whatever_is_tested_beside_it():
    """The shuffles come from the condition, also when features differ in their missing values."""
    rng, field = np.random.default_rng(0), np.arange(360) % 18
    objects = pd.DataFrame(rng.normal(10, 1, (360, 3)), columns=["f0", "f1", "f2"]).assign(
        condition=np.array(["ctrl", "a", "b"])[field % 3],
        biological_repeat=[f"r{f // 3 % 3}" for f in field],
        repeat_group=[f"r{f // 3 % 3}" for f in field],
        image_file=[f"{f}.tif" for f in field],
    )
    objects.loc[[4, 5], "f1"] = np.nan
    fovs = objects.iloc[:, 3:].drop_duplicates()

    def screened(features: list[str]) -> pd.DataFrame:
        found = feature_discovery(
            objects, fovs, features=features, control={"condition": "ctrl"}, n_permutations=199
        )
        return found.tests.set_index(["feature", "condition"])["p_cells"]

    every = screened(["f0", "f1", "f2"])
    assert every.notna().all() and every.nunique() > 3
    for feature in ("f0", "f1", "f2"):
        pd.testing.assert_series_equal(screened([feature]), every[[feature]])


def _designs() -> dict[str, tuple[dict, dict, dict, tuple | None]]:
    """A condition and its control per repeat, every control of it, and the values of each repeat
    when there is no repeat column."""
    rng = np.random.default_rng(0)

    def held(*sizes: int, mean: float = 10) -> dict[str, np.ndarray]:
        return {f"r{i}": rng.normal(mean + i, 1, n) for i, n in enumerate(sizes)}

    treated, control = held(20, 21, 22), held(22, 20, 21)
    signed, flat = held(20, 20, mean=0), {"r0": np.ones(9), "r1": np.ones(9)}
    few = {None: rng.normal(size=30)}
    return {
        "normalised": (treated, control, control, None),
        "signed": (signed, held(20, 20, mean=0), held(20, 20, mean=0), None),
        "one value": (flat, flat, flat, None),
        "a sparse repeat": (held(40, 40, 3), held(40, 41, 42), held(40, 41, 42), None),
        "a sparse repeat and another control": (
            held(40, 3),
            {k: control[k] for k in ("r0", "r1")},
            control,
            None,
        ),
        "balanced": (held(20, 60), held(20, 20), held(20, 20), None),
        "one repeat": (held(20), held(30), held(30), None),
        "no repeat column": (few, few, few, ([15, 15], [15, 15])),
        "no repeat column, too few": (few, few, few, ([1, 1], [1, 1])),
    }


@pytest.mark.parametrize("design", _designs())
def test_the_sides_tested_together_are_those_of_the_trusted_test(design, monkeypatch):
    """Made together or not, the same values are tested and every field of the row is the same."""
    by_t, by_c, every, held = _designs()[design]
    signed = any((x < 0).any() for x in [*by_t.values(), *every.values()])
    tested = []

    def spied(treated, control, *rest):
        tested.append((treated, control))
        return cell_test(treated, control, *rest)

    monkeypatch.setattr(contrast_cells, "cell_test", spied)
    given = (by_t, by_c, every, 99)
    alone = trusted_test(*given, np.random.default_rng(1), held, signed)
    sides = provided_sides(by_t, by_c, every, held, signed)
    assert (sides is None) == (design in ("balanced", "no repeat column, too few"))
    if sides is None:
        return
    assert len(tested) == 1
    assert all(np.array_equal(a, b) for a, b in zip(tested[0], sides, strict=True))
    (made,) = cell_tests(*(side[:, None] for side in sides), 99, np.random.default_rng(1))
    together = trusted_test(*given, np.random.default_rng(1), held, signed, made)
    assert len(tested) == 1  # the test made is the one read
    pd.testing.assert_series_equal(pd.Series(together), pd.Series(alone))


def test_a_test_unresolved_among_its_shuffles_is_so_together_too(monkeypatch):
    """A shuffle that even the direct sums leave undecided: d is defined, the p is not."""
    real = _cell_sums.scored
    monkeypatch.setattr(_cell_sums, "scored", lambda *given: (real(*given)[0], True))
    values = np.random.default_rng(0).normal(size=(12, 2))
    for column, test in enumerate(cell_tests(values[:6], values[6:], 99, np.random.default_rng(5))):
        single = cell_test(values[:6, column], values[6:, column], 99, np.random.default_rng(5))
        assert test.unresolved and np.isnan(test.p) and np.isfinite(test.d)
        assert np.array_equal(test, single, equal_nan=True)


def test_the_screen_tests_features_together_the_same_in_any_worker_and_order(monkeypatch):
    rng, field = np.random.default_rng(0), np.arange(240) % 12
    names = [f"f{i}" for i in range(6)]
    objects = pd.DataFrame(rng.normal(10, 1, (240, 6)), columns=names).assign(
        condition=np.where(field % 2, "drug", "ctrl"),
        biological_repeat=[f"r{f // 2 % 3}" for f in field],
        repeat_group=[f"r{f // 2 % 3}" for f in field],
        image_file=[f"{f}.tif" for f in field],
    )
    fovs = objects.iloc[:, 6:].drop_duplicates()
    made, real = [], _discovery_tests.cell_tests

    def spied(*given):
        made.append(real(*given))
        return made[-1]

    monkeypatch.setattr(_discovery_tests, "cell_tests", spied)

    def screened(features: list[str], n_jobs: int = 1) -> pd.DataFrame:
        control = {"condition": "ctrl"}
        given = {"features": features, "control": control, "n_permutations": 199}
        tests = feature_discovery(objects, fovs, n_jobs=n_jobs, **given).tests
        return tests.set_index("feature").loc[names]

    one = screened(names)
    assert len(made) == 1 and [test.p for test in made[0]] == one["p_cells"].tolist()
    pd.testing.assert_frame_equal(screened(names, 2), one)
    pd.testing.assert_frame_equal(screened(names[::-1]), one)
    monkeypatch.setattr(_discovery_tests, "FEATURES_TOGETHER", 2)
    pd.testing.assert_frame_equal(screened(names), one)
