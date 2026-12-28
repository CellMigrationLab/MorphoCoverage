"""Tests of ``sampling_unit.contrast_sampling``: fields drawn within a repeat, the d interval."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from _helpers_workflows import _scenario_report

from morphocoverage.sampling_unit.contrast_sampling import (
    MIN_FIELDS,
    _draws,
    _Side,
    noncentral_d_interval,
    sampling_row,
)
from morphocoverage.statistics import cohen_d

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"


def test_the_exact_interval_of_d_covers_at_its_level() -> None:
    # B1: every new interval with a coverage test (AGENTS.md).
    rng = np.random.default_rng(10)
    covered, reps, true = 0, 1500, 0.8
    for _ in range(reps):
        first, second = rng.normal(true, 1, 6), rng.normal(0, 1, 5)
        low, high = noncentral_d_interval(cohen_d(first, second), 6, 5)
        covered += low <= true <= high
    assert 0.93 <= covered / reps <= 0.97
    assert all(np.isnan(noncentral_d_interval(0.5, 1, 6)))


def _fields(values: np.ndarray) -> list[list[np.ndarray]]:
    """One side, no wells: one field per value."""
    return [[np.array([v]) for v in values]]


def test_shown_within_a_repeat_holds_its_false_alarm_rate_and_needs_five_fields() -> None:
    # B1, A16: the percentile bootstrap called a null difference "shown" in 22% of 3-vs-3
    # comparisons and 11-15% from 5 vs 4; one image per field and no wells now gets the
    # exact interval, and fewer than 5 fields a side is not assessable.
    rng = np.random.default_rng(11)
    shown = 0
    for _ in range(400):
        t, c = rng.normal(0, 1, 5), rng.normal(0, 1, 5)
        row = sampling_row(_fields(t), _fields(c), cohen_d(t, c), rng, n_boot=50)
        assert row["interval"] == "noncentral t" and row["assessable"]
        shown += row["resolved"]
    assert shown / 400 <= 0.08
    few = sampling_row(_fields([5.0, 6, 7]), _fields([0.0, 1, 2]), 5.0, rng, n_boot=50)
    assert not few["assessable"] and not few["resolved"]
    assert np.isfinite(few["d_low"])  # kept for the plan of the next experiment
    # Wells or several observations per field: the bootstrap, as before.
    wells = [[np.array([1.0, 2.0]), np.array([1.5, 2.5])]] * 3
    row = sampling_row(wells, wells, 0.1, rng, n_boot=50)
    assert row["interval"] == "bootstrap"


def test_question_2_says_not_assessable_below_five_fields_a_side() -> None:
    # e01: three fields a side in each repeat.
    text = " ".join(_scenario_report("e01_two_repeats").summary("full").split())
    assert f"at least {MIN_FIELDS} fields for each condition in each repeat are needed" in text
    assert "yes, in these wells" not in text
    assert "not assessed: too few fields" not in text


def test_the_moderated_paired_t_borrows_the_familys_variance() -> None:
    # A10: the P1 candidate (limma-style empirical Bayes) for 3 near-identical repeats.
    sys.path.insert(0, str(SCENARIOS.parent / "simulations"))
    try:
        from decisions.candidates import repeat_means
    finally:
        sys.path.remove(str(SCENARIOS.parent / "simulations"))
    rng = np.random.default_rng(15)
    family = {f"f{i}": rng.normal(0, 0.18, 3) for i in range(30)}
    family["steady"] = np.array([0.180, 0.182, 0.184])
    found = repeat_means.moderated_t(family)
    assert repeat_means.t_summary(family["steady"])["p"] < 1e-3
    assert found["steady"]["p"] > 0.01
    assert found["steady"]["prior_df"] > 0
    # Calibrated under the null at 3 repeats: about 5% of the features at p <= 0.05.
    rejected = [
        result["p"] <= 0.05
        for _ in range(200)
        for result in repeat_means.moderated_t(
            {f"f{i}": rng.normal(0, rng.choice([0.1, 0.2]), 3) for i in range(20)}
        ).values()
    ]
    assert 0.03 <= np.mean(rejected) <= 0.07


def test_several_cells_a_field_show_no_more_differences_than_the_interval_says() -> None:
    """5 fields a side of 3 cells, no difference: the percentiles alone said "shown" in 12% (km
    1.6-b); widened for the number of fields, in about 5%."""
    rng = np.random.default_rng(7)
    shown, alone = 0, 0
    for _ in range(600):
        t, c = (
            [[rng.normal(field, 0.84, 3) for field in rng.normal(0, 0.55, 5)]] for _ in range(2)
        )
        d = cohen_d(np.concatenate(t[0]), np.concatenate(c[0]))
        row = sampling_row(t, c, d, rng, n_close=0)
        ends = d + (np.array([row["d_low"], row["d_high"]]) - d) / row["widened"]
        shown += row["resolved"]
        alone += ends[0] > 0 or ends[1] < 0
    assert alone / 600 > 0.09
    assert shown / 600 < 0.075


def test_a_signal_in_one_field_only_is_not_shown() -> None:
    """Spots per cell, 0 everywhere but in one treated field: the draws without that field had
    no d and were left out, so every draw left showed the difference (km 1.6-a)."""
    c = [[np.zeros(3) for _ in range(6)]]
    t = [[*c[0][:5], np.ones(3)]]
    d = cohen_d(np.concatenate(t[0]), np.concatenate(c[0]))
    row = sampling_row(t, c, d, np.random.default_rng(42))
    assert row["assessable"] and not row["resolved"] and not row["small"]
    assert row["d_low"] < 0 < d < row["d_high"]
    # The error of the difference holds the draws without the field too: sqrt(1/6 * 5/6 / 6).
    assert row["difference_se"] == pytest.approx(0.152, rel=0.1)


def _one_by_one(t_units, c_units, rng, n_boot, by_unit, by_field) -> np.ndarray:
    """The reference: every resample drawn and read on its own (before 25 December 2026)."""

    def side(units):
        units = [u for u in units if u]
        picks = rng.integers(len(units), size=len(units)) if by_unit else range(len(units))
        taken = []
        for unit in (units[int(i)] for i in picks):
            fields = rng.integers(len(unit), size=len(unit)) if by_field else range(len(unit))
            taken += [unit[j] for j in fields]
        return np.concatenate(taken)

    rows = []
    for _ in range(n_boot):
        t, c = side(t_units), side(c_units)
        few = len(t) < 2 or len(c) < 2
        d = np.nan if few else cohen_d(t, c)
        if np.ptp(np.concatenate([t, c])) == 0:  # one same value everywhere: no difference
            d = 0.0
        rows.append((np.nan,) * 3 if few else (d, t.mean(), c.mean()))
    return np.array(rows, dtype=float)


@pytest.mark.parametrize(("by_unit", "by_field"), [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("fields", [(2, 2), (2, 3), (7,)])
def test_resamples_read_once_give_the_same_numbers(fields, by_unit, by_field) -> None:
    """The same random numbers in the same order and the same digits: wells of as many fields
    and of different numbers, an empty field and an empty well, values of any size, a constant."""
    make = np.random.default_rng(12)
    for size, spread in ((1.0, 1.0), (1e-300, 1.0), (1e200, 5.0), (0.1, 0.0)):
        t_units, c_units = (
            [[size * (3 + spread * make.normal(size=n)) for n in range(count)] for count in fields]
            for _ in range(2)
        )
        t_units.append([])
        old, new = np.random.default_rng(1), np.random.default_rng(1)
        expected = _one_by_one(t_units, c_units, old, 60, by_unit, by_field)
        found = _draws(_Side(t_units), _Side(c_units), new, 60, by_unit, by_field)
        np.testing.assert_array_equal(found, expected)
        assert old.bit_generator.state == new.bit_generator.state
