"""Feature columns that equal the output of a random number generator (issue 786)."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

import morphocoverage as mc
from morphocoverage import _generator_match as gm

N = 600
UNLISTED = 987_654_321  # a seed outside SEEDS: values that must never match


def _check(**columns) -> mc.DataCheck:
    """The data check of a table with these feature columns, in two conditions."""
    n = len(next(iter(columns.values())))
    objects = pd.DataFrame(
        {
            "condition": np.where(np.arange(n) < n // 2, "control", "drug"),
            "biological_repeat": "r1",
            "position_id": [f"p{i // 10}" for i in range(n)],
            **columns,
        }
    )
    fovs = objects[["condition", "biological_repeat", "position_id"]].drop_duplicates()
    return mc.check_tables(objects, fovs, feature_cols=list(columns), observation_unit="cell")


def _found(check: mc.DataCheck) -> list:
    return [p for p in check.warnings if "random number generator" in p.title]


def _python(seed: int, name: str, *arguments: float) -> np.ndarray:
    generator = random.Random(seed)
    return np.array([getattr(generator, name)(*arguments) for _ in range(N)])


DRAWN = {
    "np.random.seed(42), normal": lambda: np.random.RandomState(42).normal(100, 15, N),
    "np.random.seed(0), uniform": lambda: np.random.RandomState(0).uniform(2, 9, N),
    "np.random.default_rng(42), normal": lambda: np.random.default_rng(42).normal(100, 15, N),
    "np.random.default_rng(123), uniform": lambda: np.random.default_rng(123).uniform(2, 9, N),
    "random.seed(1), uniform": lambda: _python(1, "uniform", 2, 9),
    "random.seed(1), gauss": lambda: _python(1, "gauss", 100, 15),
    "random.seed(2024), normalvariate": lambda: _python(2024, "normalvariate", 100, 15),
}
KEPT = {
    "as drawn": lambda x: x,
    "3 decimals": lambda x: x.round(3),
    "6 digits": lambda x: np.array([float(f"{v:.6g}") for v in x]),
    "float32": lambda x: x.astype(np.float32),
    "float32 as text": lambda x: np.array([float(str(v)) for v in x.astype(np.float32)]),
    "other unit, reversed": lambda x: 7 - 1e-4 * x,
}


@pytest.mark.parametrize("source", DRAWN)
@pytest.mark.parametrize("kept", KEPT)
def test_every_generator_matches_at_the_precision_the_table_keeps(source, kept):
    (problem,) = _found(_check(area=KEPT[kept](DRAWN[source]())))
    assert problem.where == (
        f"observation table, 'area': 600 values equal {source} draws from number 1, "
        "shifted and scaled."
    )


@pytest.mark.parametrize(("source", "skip"), [key for key in gm.SOURCES if key[1]])
def test_normal_draws_after_an_odd_number_of_uniform_draws(source, skip):
    generator = random.Random(5) if "random.seed({}), " in source[:17] else None
    if generator is None:
        numpy = np.random.RandomState(5)
        numpy.random_sample(skip)
        x = numpy.normal(3, 2, N)
    else:
        generator.random()
        x = [getattr(generator, source.split(", ")[1])(3, 2) for _ in range(N)]
    assert source.format(5) in _found(_check(area=x))[0].where


def test_the_message_is_a_fact_to_check_and_the_analysis_goes_on():
    check = _check(area=DRAWN["np.random.default_rng(42), normal"]())
    (problem,) = _found(check)
    assert check.ok and problem.level == "warning"
    assert problem.title == "The values of 'area' equal the output of a random number generator."
    assert problem.fix == (
        "Check that they are not placeholder or simulated values left in by mistake. In "
        "simulated or example data this is expected. No value was removed."
    )


def test_the_columns_without_a_match_are_counted_beside_one_that_matches():
    other = np.random.default_rng(UNLISTED).normal(5, 1, N)
    check = _check(area=DRAWN["np.random.default_rng(42), normal"](), intensity=other)
    assert "'intensity'" not in _found(check)[0].title
    assert any(line.startswith("1 feature column compared") for line in check.understood)


def test_columns_drawn_one_after_another_are_all_found():
    rng = np.random.default_rng(7)  # the last columns start far beyond FIRST_DRAWS
    columns = {f"f{i}": rng.normal(i, 1 + i, N).round(4) for i in range(30)}
    (problem,) = _found(_check(**columns))
    assert "'f0'" in problem.title and "and 22 more" in problem.title
    names = list(columns)
    _, matches = gm.match_columns(names, lambda name, rows: columns[name][rows], N)
    assert [m.column for m in matches] == names
    assert [m.first for m in matches] == [1 + N * i for i in range(30)]


def test_columns_drawn_as_one_matrix_are_found():
    drawn = np.random.RandomState(42).standard_normal((N, 12)) * np.arange(1, 13) + 50
    (problem,) = _found(_check(**{f"f{i}": drawn[:, i] for i in range(12)}))
    assert "and 4 more" in problem.title
    assert "draws from number 2, one draw in 12" in problem.where


@pytest.mark.parametrize("used_a_draw", [True, False])
def test_missing_values_whether_or_not_they_used_a_draw(used_a_draw):
    missing = np.random.default_rng(UNLISTED).random(N) < 0.2
    x = np.full(N, np.nan)
    if used_a_draw:
        x = np.random.default_rng(42).normal(100, 15, N)
        x[missing] = np.nan
    else:
        x[~missing] = np.random.default_rng(42).normal(100, 15, (~missing).sum())
    (problem,) = _found(_check(area=x))
    assert f"{(~missing).sum()} values equal" in problem.where


def test_a_gap_after_the_first_values_is_counted_too():
    x = np.random.default_rng(42).normal(100, 15, N)
    x[400:420] = np.nan
    assert _found(_check(area=x))


def test_values_drawn_per_condition():
    rng = np.random.default_rng(42)
    x = np.concatenate([rng.normal(100, 10, N // 2), rng.normal(140, 25, N // 2)])
    (problem,) = _found(_check(area=x))
    assert "'area' in condition 'control': 300 values" in problem.where
    assert "'area' in condition 'drug': 300 values" in problem.where
    assert "draws from number 301" in problem.where
    # One condition alone, the other measured.
    x[: N // 2] = np.random.default_rng(UNLISTED).normal(100, 10, N // 2)
    (problem,) = _found(_check(area=x))
    assert "'drug'" in problem.where and "'control'" not in problem.where


def test_counts_integers_constants_few_values_short_and_rounded_columns_never_match():
    """Each made with a listed seed, so only the rule keeps it from matching."""
    draws = np.random.default_rng(42).normal(0, 1, N)
    short = gm.MIN_VALUES - 1
    never = {
        "count": np.random.default_rng(42).poisson(20, N),
        "integer": (1000 * draws).round(),
        "constant": np.full(N, 0.123456),
        "few": np.random.default_rng(42).choice([0.1234, 0.5678, 0.9123], N),
        "rounded": draws.round(1),
        "short": np.where(np.arange(N) < short, draws, np.nan),
    }
    for name, values in never.items():
        assert not _found(_check(**{name: values})), name
    assert _found(_check(enough=np.where(np.arange(N) < short + 1, draws, np.nan)))


def test_other_values_never_match_even_at_the_fewest_rows_and_coarsest_rounding():
    rng = np.random.default_rng(UNLISTED)
    columns = {f"f{i}": rng.normal(0, 1, gm.MIN_VALUES).round(2) for i in range(300)}
    compared, matches = gm.match_columns(
        list(columns), lambda name, rows: columns[name][rows], gm.MIN_VALUES
    )
    assert compared > 250 and matches == []


def test_the_chance_of_a_false_match_stated_in_the_module():
    streams = len(gm.SOURCES) * len(gm.SEEDS)
    places = streams * (gm.FIRST_DRAWS + gm._MATRIX_ROWS * gm.MAX_STEP)
    trials = places * 3 * 500 * (1 + gm.MAX_CONDITIONS)
    q = 10 / gm.MIN_STEPS  # 20 h / R, with R at least MIN_STEPS steps of 2 h
    assert trials * q ** (gm.MIN_VALUES - 2) < 1e-12


def test_one_changed_value_or_sorted_rows_hide_a_match_and_the_check_says_so():
    x = np.random.default_rng(42).normal(100, 15, N)
    changed = x.copy()
    changed[-1] += 1
    # Changed in the last row: the first condition still matches by itself.
    (problem,) = _found(_check(area=changed))
    assert "'control'" in problem.where and "'drug'" not in problem.where
    check = _check(area=np.sort(x))
    assert not _found(check)
    assert any("This proves nothing" in line for line in check.understood)


def test_a_very_wide_table_is_compared_in_part_and_the_check_says_so(monkeypatch):
    said = "Only the first 3 of 4 feature columns were compared with the output of common random"
    other = np.random.default_rng(UNLISTED)
    columns = {f"f{i}": other.normal(size=N) for i in range(3)}
    late = {"late": np.random.default_rng(42).normal(100, 15, N)}
    assert _found(_check(**columns, **late))  # below the limit nothing is left out
    assert "Only the first" not in " ".join(_check(**columns, **late).understood)
    monkeypatch.setattr("morphocoverage._feature_rules.MAX_COLUMNS", 3)
    check = _check(**columns, **late)
    assert not _found(check)
    assert said in " ".join(check.summary(detail="full").split())
    assert "3 feature columns compared with" in " ".join(check.understood)
    assert "Only the first" not in " ".join(_check(**columns).understood)


def test_a_table_of_text_or_without_conditions_is_checked_without_raising():
    objects = pd.DataFrame({"position_id": ["p"] * N, "text": ["a"] * N})
    objects["area"] = np.random.default_rng(42).normal(100, 15, N)
    check = mc.check_tables(objects, feature_cols=["text", "area", "absent"])
    assert len(_found(check)) == 1
