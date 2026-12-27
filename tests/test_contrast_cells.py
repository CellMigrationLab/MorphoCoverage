"""The cell-level test (Plot&Stats) with its balance check (“Do the conditions differ?”,
``contrast_cells``)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from morphocoverage._too_few import MIN_PER_REPEAT, MIN_VALUES, too_few_values
from morphocoverage.retrospective.report_status import conditions_status
from morphocoverage.sampling_unit import contrast_cells
from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.sampling_unit.contrast_cells import (
    ALPHA,
    MIN_BALANCED,
    balanced_draws,
    cell_randomization,
    cell_table,
    chance_without_effect,
    effective_per_well,
    normalised,
    permutations_for,
    refined,
    repeats_to_balance,
    sparse,
    trusted_test,
)
from morphocoverage.sampling_unit.contrast_repeats import across_repeats
from morphocoverage.sampling_unit.reading_text import _cell_version

LAB = Path(__file__).resolve().parents[1] / "data" / "lab"
sys.path.insert(0, str(LAB))
import catalog


def test_the_chance_without_an_effect_matches_the_simulation():
    """No variation between repeats: the nominal 5%; 30 cells a well at s = 0.25 and 0.5: the
    15-17% and 32-36% of data/simulations/test_choice.py (normalised to the control)."""
    assert chance_without_effect(30, 0.0) == pytest.approx(ALPHA)
    assert 0.14 < chance_without_effect(30, 0.25) < 0.18
    assert 0.33 < chance_without_effect(30, 0.5) < 0.40
    # More cells a well make it worse, not better.
    assert chance_without_effect(100, 0.25) > chance_without_effect(30, 0.25)


def test_the_randomization_test_is_on_cohens_d_over_the_observations():
    rng = np.random.default_rng(0)
    same = np.arange(20.0)
    d, p = cell_randomization(same, same.copy(), 199, rng)
    assert d == pytest.approx(0.0) and p == pytest.approx(1.0)
    d, p = cell_randomization(same + 100, same, 199, rng)
    assert d > 5 and p == pytest.approx(1 / 200)


def test_a_repeat_too_small_to_balance_to_is_named():
    assert sparse({"1": 100, "2": 100, "3": 20}) == ["3"]
    assert sparse({"1": 100, "2": 30}) == []
    assert sparse({"1": 6, "2": MIN_BALANCED - 1}) == ["2"]
    # One repeat holding many more leaves the others ordinary: against the median, not the
    # largest (data/simulations/unbalanced.py).
    assert sparse({"1": 240, "2": 30, "3": 30}) == []


def _side(treated, control, other_control_repeats=0):
    """A condition's side: (cells, shift) per repeat it was imaged in, and the control's cells
    per repeat, plus control repeats it was not imaged in (30 cells each)."""
    rng = np.random.default_rng(1)
    by_t = {r: 10 + rng.normal(shift, 1, n) for r, (n, shift) in treated.items()}
    by_c = {r: 10 + rng.normal(0, 1, n) for r, n in control.items()}
    others = {f"other{i}": 10 + rng.normal(0, 1, 30) for i in range(other_control_repeats)}
    return {
        "treated_by_repeat": by_t,
        "control_by_repeat": by_c,
        "control_all": {**by_c, **others},
        "control_condition": "CTRL",
    }


def _cells(**sides):
    rng_for = lambda condition, values: np.random.default_rng(0)
    return cell_table(sides, pd.DataFrame(), 199, rng_for).set_index("condition")


def test_balanced_repeats_are_tested_as_provided_only():
    even = _side({"1": (30, 0.5), "2": (32, 0.5), "3": (28, 0.5)}, {"1": 30, "2": 30, "3": 31})
    row = _cells(KD=even).loc["KD"]
    assert not row["unbalanced"] and row["spread"] < 1.25
    assert np.isnan(row["p_balanced"]) and row["p_cells"] < 0.05
    # One repeat: the variation between repeats is unknown, so the chance is a range.
    assert row["chance_low"] < row["chance_high"]


def test_one_repeat_holding_more_than_a_quarter_more_is_balanced():
    """The effect sits in the repeat holding most cells: pooled, it dominates d; balanced,
    every repeat weighs the same."""
    uneven = _side({"1": (120, 1.0), "2": (40, 0.0), "3": (40, 0.0)}, {"1": 40, "2": 40, "3": 40})
    row = _cells(KD=uneven).loc["KD"]
    assert row["unbalanced"] and row["spread"] == pytest.approx(3.0)
    assert (row["balanced_cells"], row["balanced_control_cells"]) == (40, 40)
    assert row["d_cells"] > 0.6 and 0.1 < row["d_balanced"] < row["d_cells"] - 0.2


def test_a_control_from_repeats_the_condition_lacks_is_unbalanced():
    others = _side({"1": (30, 0.5), "2": (30, 0.5), "3": (30, 0.5)}, {"1": 30, "2": 30, "3": 30}, 3)
    row = _cells(KD=others).loc["KD"]
    assert row["unbalanced"] and row["other_control_repeats"] == 3
    assert row["p_balanced"] > 0 and row["q_balanced"] == row["p_balanced"]


def test_a_sparse_repeat_is_flagged_and_the_others_are_balanced():
    """Repeat 3 holds 8 cells against 100: balancing down to it would keep 8 of every
    repeat, so it is named and left out of the balanced test, which balances repeats 1-2."""
    tiny = _side({"1": (100, 0.5), "2": (60, 0.5), "3": (8, 0.5)}, {"1": 90, "2": 90, "3": 90})
    row = _cells(KD=tiny).loc["KD"]
    assert row["unbalanced"] and row["sparse_repeats"] == ["3"]
    assert row["balanced_repeats"] == 2 and row["balanced_cells"] == 60
    assert row["p_balanced"] < 0.05 and row["p_balanced_normalised"] < 0.05
    # The test as provided keeps every cell, the sparse repeat's too.
    assert row["observations"] == 168 and row["p_cells"] < 0.05


def test_a_sparse_control_repeat_is_left_out_of_both_sides():
    tiny = _side({"1": (40, 0.5), "2": (40, 0.5), "3": (40, 0.5)}, {"1": 40, "2": 40, "3": 4})
    row = _cells(KD=tiny).loc["KD"]
    assert row["sparse_repeats"] == ["3"] and row["balanced_repeats"] == 2


def test_with_every_repeat_sparse_nothing_is_balanced():
    tiny = _side({"1": (4, 0.5), "2": (3, 0.5)}, {"1": 4, "2": 3}, 1)
    row = _cells(KD=tiny).loc["KD"]
    assert row["unbalanced"] and row["balanced_repeats"] == 0 and np.isnan(row["p_balanced"])


def test_with_nothing_to_balance_a_control_from_other_repeats_gives_no_number():
    """The table withholds the test as provided when its control pools a repeat the condition
    lacks; with no balanced test to read instead, the reading and the feature screen used to
    read that test (#292)."""
    tiny = _side({"1": (4, 0.5), "2": (3, 0.5)}, {"1": 4, "2": 3}, 1)
    row = _cells(KD=tiny).loc["KD"]
    assert row["p_cells_normalised"] < 1 and _cell_version(row)[0] == ""
    sides = tiny["treated_by_repeat"], tiny["control_by_repeat"], tiny["control_all"]
    test = trusted_test(*sides, 199, np.random.default_rng(0))
    assert np.isnan(test["d"]) and np.isnan(test["p"])
    # A control from the condition's own repeats keeps its test as provided.
    own = trusted_test(*sides[:2], sides[1], 199, np.random.default_rng(0))
    assert np.isfinite(own["p"]) and not own["balanced"]


def test_the_balanced_permutation_p_is_calibrated_without_an_effect(monkeypatch):
    """#89: the balanced p is one permutation test (labels shuffled within each repeat, the
    statistic on balanced draws), so without an effect it gives p <= 0.05 in 5% of
    experiments, within Monte Carlo error, on raw and on normalised values. 800 experiments
    of 3 repeats holding 36/12/12 cells against 20 a repeat, with a gain and a level per
    repeat that both wells share (owner, 2026-10-05)."""
    monkeypatch.setattr(contrast_cells, "BALANCED_DRAWS", 10)
    monkeypatch.setattr(contrast_cells, "BALANCED_PERMUTATIONS", 99)
    rng = np.random.default_rng(7)
    experiments = 800
    hits = {False: 0, True: 0}
    for _ in range(experiments):
        treated, control = [], []
        for cells in (36, 12, 12):
            gain, level = np.exp(rng.normal(0, 0.2)), 10 + rng.normal(0, 1)
            treated.append(gain * (level + rng.normal(0, 1, cells)))
            control.append(gain * (level + rng.normal(0, 1, 20)))
        for scale in hits:
            hits[scale] += balanced_draws(treated, control, rng, scale)[1] <= ALPHA
    error = 3 * np.sqrt(ALPHA * (1 - ALPHA) / experiments)
    for count in hits.values():
        assert abs(count / experiments - ALPHA) < error


def test_a_withheld_test_leaves_the_correction_family():
    """#292: KD2 is imaged in repeats 1-2 of the control's 1-3, so its test as provided pools a
    repeat it lacks and is withheld. It shares the sub-experiment with KD, but leaves its
    family: KD's q as provided is corrected over the one test reported, as without KD2, and
    KD2's has no q. Its balanced test, against its own repeats, stays in that family
    (owner, 2026-10-05)."""
    control = {"1": 40, "2": 40, "3": 40}
    kd = _side({"1": (40, 0.6), "2": (40, 0.6), "3": (40, 0.6)}, control)
    kd2 = _side({"1": (40, 0.1), "2": (40, 0.1)}, {"1": 40, "2": 40})
    kd2["control_all"] = kd["control_all"]
    both = _cells(KD=kd, KD2=kd2)
    alone = _cells(KD=kd)
    assert both.loc["KD", "experiment"] == both.loc["KD2", "experiment"]
    assert both.loc["KD2", "other_control_repeats"] == 1
    for version in ("cells", "cells_normalised"):
        assert np.isnan(both.loc["KD2", f"q_{version}"])
        assert np.isfinite(both.loc["KD2", f"p_{version}"])
        assert both.loc["KD", f"q_{version}"] == both.loc["KD", f"p_{version}"]
        assert both.loc["KD", f"q_{version}"] == alone.loc["KD", f"q_{version}"]
    assert np.isfinite(both.loc["KD2", "q_balanced"])


@pytest.fixture(scope="module")
def screen():
    data = catalog.load("cct8_filopodia_screen")
    return condition_contrast(
        *data.tables, feature="Filopodia number", control=data.control, observation_unit="cell"
    )


def test_the_screen_is_given_as_provided_and_balanced(screen):
    """Each condition's control is pooled from 18 repeats against its own 3: MAP4K4#5 reads
    d -0.10 pooled, and above its own repeats' control once balanced, as in every repeat."""
    cells = screen.cells.set_index("condition")
    assert cells["unbalanced"].all() and (cells["other_control_repeats"] == 15).all()
    assert cells.loc["siMAP4K4#5", "d_cells"] < 0 < cells.loc["siMAP4K4#5", "d_balanced"]
    assert (screen.repeats.set_index("condition").loc["siMAP4K4#5", "higher"]) == 3
    joined = " ".join(screen.summary().split())
    assert "Cell-level screen (exploratory, as in Plot&Stats)" in joined
    pooled = "the control as provided is pooled from 15 biological repeats the condition was"
    assert f"{pooled} not imaged in" in joined
    assert "gives p ≤ 0.05 with no effect" in joined and "⚠️" not in screen.summary()
    status, headline = conditions_status(screen, None)
    assert status.name == "OK"
    assert headline.startswith(
        "Filopodia number, 12 conditions against the control, each in 3 biological repeats "
        "(18 in all): reproducible"
    )
    # Normalised to its own repeats' control, MAP4K4#5 is above it as in every repeat.
    assert cells.loc["siMAP4K4#5", "d_cells_normalised"] > 0


def test_a_pilot_of_one_repeat_leads_with_the_cell_level_test():
    data = catalog.load("cct8_cdm_morphology")
    objects, fovs = data.tables
    one = condition_contrast(
        objects[objects["biological_repeat"] == "1"],
        fovs[fovs["biological_repeat"] == "1"],
        feature="Area",
        control=data.control,
        observation_unit="cell",
    )
    text = " ".join(one.summary().split())
    # The reading leads, then the cell-level test, the one that responds with one repeat.
    assert text.startswith("Reading, condition by condition") and "Balance" not in text
    assert text.index(
        "Cell-level screen (as in Plot&Stats), describing the cells imaged"
    ) < text.index("contrast fields")
    assert (one.cells["chance_low"] < one.cells["chance_high"]).all()
    # The full report states the assumed variation between repeats.
    full = " ".join(one.summary(detail="full").split())
    assert "with one repeat s is unknown and taken as 0.25 to 0.5" in full
    assert "⚠️" not in one.summary()


def test_normalising_divides_by_the_own_repeats_control_mean():
    values = {"1": np.array([2.0, 4.0]), "2": np.array([30.0])}
    controls = {"1": np.array([1.0, 3.0]), "2": np.array([10.0, 20.0])}
    scaled = normalised(values, controls)
    assert np.allclose(scaled["1"], [1.0, 2.0]) and np.allclose(scaled["2"], [2.0])
    # No fold change from a control mean at or below 0.
    assert normalised(values, {**controls, "2": np.array([-1.0, 1.0])}) is None


def test_a_batch_scale_shared_by_both_wells_is_removed_by_normalising():
    """Repeat 2 is imaged twice as bright and holds most cells: pooled raw values mix the
    scales, the normalised values do not."""
    rng = np.random.default_rng(3)
    by_t = {"1": 10 + rng.normal(0, 1, 30), "2": 2 * (10 + rng.normal(0, 1, 30))}
    by_c = {"1": 10 + rng.normal(0, 1, 30), "2": 2 * (10 + rng.normal(0, 1, 30))}
    side = {
        "treated_by_repeat": by_t,
        "control_by_repeat": by_c,
        "control_all": {**by_c, "3": 2 * (10 + rng.normal(0, 1, 90))},
        "control_condition": "CTRL",
    }
    row = _cells(KD=side).loc["KD"]
    assert row["d_cells"] < -0.4 and abs(row["d_cells_normalised"]) < 0.3


def test_the_paired_t_on_normalised_means_is_on_log_ratios():
    table = pd.DataFrame(
        {
            "condition": "KD",
            "control_condition": "CTRL",
            "mean": [5.0, 10.0, 20.0],
            "control_mean": [10.0, 20.0, 41.0],
            "d_objects": [-1.0, -1.0, -1.0],
        }
    )
    [row] = across_repeats(table, "biological_repeat", 0).to_dict("records")
    # Ratios of about 0.5 in every repeat: the log ratios hardly vary, so p is tiny; the raw
    # differences (-5, -10, -21) vary a lot.
    assert row["p_paired_t_normalised"] < 0.001 < row["p_paired_t"]
    signed = table.assign(control_mean=[10.0, -20.0, 41.0])
    [row] = across_repeats(signed, "biological_repeat", 0).to_dict("records")
    assert np.isnan(row["p_paired_t_normalised"]) and row["p_paired_t"] > 0


def test_the_report_names_a_very_small_repeat_once_for_its_conditions():
    data = catalog.load("cct7_cct8_glioma_cdm_tracks")
    objects, fovs = data.tables
    small = objects["biological_repeat"] == "CCT8_3"
    cut = objects[small].groupby("condition", group_keys=False).head(5)
    contrast = condition_contrast(
        pd.concat([objects[~small], cut]),
        fovs,
        feature="Mean Speed",
        control=data.control,
        observation_unit="track",
    )
    cells = contrast.cells.set_index("condition")
    assert cells.loc["siCCT8#5", "sparse_repeats"] == ["CCT8_3"]
    assert cells.loc["siCCT8#5", "balanced_repeats"] == 2
    joined = " ".join(contrast.summary().split())
    assert joined.count("holds very few tracks") == 1
    assert "siCCT8#5 and siCCT8#8: biological repeat CCT8_3 holds very few tracks" in joined
    assert "the balanced test balances the other 2 biological repeats" in joined


def test_a_dominant_repeat_raises_the_effective_cells_per_well():
    """data/simulations/unbalanced.py: 120/30/30 cells give 31% false positives at s = 0.25
    normalised, against 16% for 30/30/30; the formula at the effective 90 cells gives 32%."""
    assert effective_per_well([30, 30, 30]) == pytest.approx(30)
    assert effective_per_well([120, 30, 30]) == pytest.approx(90)
    assert chance_without_effect(effective_per_well([120, 30, 30]), 0.25) == pytest.approx(
        0.3155, abs=0.001
    )


def test_the_balanced_test_carries_its_own_chance():
    uneven = _side({"1": (120, 0.5), "2": (40, 0.5), "3": (40, 0.5)}, {"1": 40, "2": 40, "3": 40})
    row = _cells(KD=uneven).loc["KD"]
    # As provided the dominant repeat weighs most; balanced keeps 40 of each.
    # 88 effective cells against 40 count as 2 * 88 * 40 / 128 = 55 a side, not as their average
    # of 64 (owner, 26 December 2026).
    assert effective_per_well([120, 40, 40]) == pytest.approx(88)
    assert row["per_well"] == pytest.approx(55)
    assert row["chance_balanced_low"] < row["chance_low"]
    assert row["chance_balanced_high"] < row["chance_high"]


def test_a_balanced_test_left_with_one_repeat_gives_way_to_the_test_as_provided() -> None:
    # B5: the image-level "balanced" test kept R3 alone (the other repeats had fewer than 5
    # control images) and the reading quoted it as the condition's image-level q.
    rng = np.random.default_rng(3)
    by_t = {"R1": rng.normal(1, 1, 3), "R2": rng.normal(1, 1, 4), "R3": rng.normal(1, 1, 12)}
    by_c = {"R1": rng.normal(0, 1, 3), "R2": rng.normal(0, 1, 4), "R3": rng.normal(0, 1, 12)}
    assert repeats_to_balance(by_t, {"R1", "R2"}, unbalanced=True) == []
    assert repeats_to_balance(by_t, {"R1"}, unbalanced=True) == ["R2", "R3"]
    test = trusted_test(by_t, by_c, by_c, 199, np.random.default_rng(0))
    assert not test["balanced"]
    assert test["observations"] == 19 and test["control_observations"] == 19
    assert np.isfinite(test["p"])


def test_the_shuffles_let_the_smallest_q_reach_alpha():
    assert permutations_for(100, 999) == 2000
    assert permutations_for(10, 999) == 999
    for family in (50, 210, 300):
        shuffles = permutations_for(family, 999)
        assert family / (shuffles + 1) < 0.05


def test_only_a_small_p_is_rerun_seeded_by_its_own_identity():
    """A family of 100 at 99 shuffles: the clear difference is rerun with 2000 and its q can
    reach 0.05; the null one, above 0.05, keeps its p and shuffles. The rerun is seeded from
    the test, so the order of the tests does not change it."""
    rng = np.random.default_rng(0)
    clear = (rng.normal(3, 1, 40), rng.normal(0, 1, 40))
    null = (rng.normal(0, 1, 40), rng.normal(0, 1, 40))
    _, p_clear = cell_randomization(*clear, 99, rng)
    _, p_null = cell_randomization(*null, 99, rng)
    index = [f"t{i}" for i in range(100)]
    p = pd.Series([p_clear, p_null] + [0.5] * 98, index=index)
    family = pd.Series(0, index=index)
    used = pd.Series(99, index=index)
    retests = {"t0": [clear], "t1": [null]}

    def seeded(name):
        return np.random.default_rng(int(name[1:]))

    values, shuffles = refined(p, family, used, retests, seeded)
    assert p_clear == pytest.approx(1 / 100) and values[0] == pytest.approx(1 / 2001)
    assert shuffles[0] == 2000 and shuffles[1] == 99 and values[1] == p_null
    assert 100 * values[0] < 0.05
    again, _ = refined(p[::-1], family, used, retests, seeded)
    assert again[-1] == values[0]


def test_the_balanced_test_is_rerun_with_more_labellings():
    """#89: the balanced test is one permutation test; its rerun draws new labellings and
    keeps the observed statistic, so its p moves to the finer grid of ``B`` and its d stays."""
    rng = np.random.default_rng(1)
    treated = [rng.normal(0.8, 1, n) for n in (60, 30, 30)]
    control = [rng.normal(0, 1, 30) for _ in range(3)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(contrast_cells, "BALANCED_DRAWS", 5)
        d, p, per_t, per_c, rerun = balanced_draws(treated, control, np.random.default_rng(2))
        assert (per_t, per_c) == (30, 30) and d > 0.5
        assert p == pytest.approx(1 / (contrast_cells.BALANCED_PERMUTATIONS + 1))
        assert rerun(1999, np.random.default_rng(3)) == pytest.approx(1 / 2000)


def test_the_screen_reruns_its_small_p_values_and_says_so(designs):
    """E4 holds 4 tests in its sub-experiment: at 99 shuffles none needs more, the family
    being small; the head says nothing then. With 100 features the screen states them."""
    _, discovery = designs["E4"]
    assert set(discovery.tests["permutations"].dropna()) <= {99, 999}
    assert "rerun with" not in discovery.summary()


def _values(*sizes):
    return {f"R{i}": np.arange(n, dtype=float) for i, n in enumerate(sizes)}


@pytest.mark.parametrize(
    ("treated", "control", "few"),
    [
        ((1, 1, 1, 1), (1, 1, 1, 1), True),  # a western blot
        ((1, 1, 1, 1, 1), (1, 1, 1, 1, 1), True),  # enough in total, one per repeat
        ((2, 2, 1), (2, 2, 1), False),  # exactly both limits
        ((2, 2), (2, 2), True),  # 4 in total
        ((4,), (9,), True),  # one repeat, 4 values on one side
        ((9,), (4,), True),  # the control's side counts too
        ((5,), (5,), False),
        ((1, 1, 2, 2), (3, 3, 3, 3), True),  # a median of 1.5
        ((20, 20, 1, 20), (20, 20, 20, 20), False),  # one small repeat among larger ones
    ],
)
def test_the_exploratory_test_needs_two_values_a_typical_repeat_and_five_in_all(
    treated, control, few
):
    """Both limits, on the condition's side and on the control's (owner, 2026-12-22, #788)."""
    assert (MIN_PER_REPEAT, MIN_VALUES) == (2, 5)
    assert too_few_values(_values(*treated), _values(*control)) is few
    test = trusted_test(
        _values(*treated), _values(*control), _values(*control), 99, np.random.default_rng(0)
    )
    assert test["too_few"] is few and (not few or np.isnan([test["d"], test["p"]]).all())


def test_a_whole_table_comparison_counts_the_values_of_each_repeat():
    """Compared over the whole table, one animal per row is one value per repeat."""
    side = {None: np.arange(6.0)}
    assert too_few_values(side, side) is False
    assert too_few_values(side, side, ([1] * 6, [1] * 6)) is True
    assert too_few_values(side, side, ([3, 3], [2, 4])) is False


def test_a_condition_with_too_few_values_leaves_the_correction_family():
    enough = _side({"1": (20, 0.3), "2": (20, 0.3), "3": (20, 0.3)}, {"1": 20, "2": 20, "3": 20})
    blot = _side({"1": (1, 3), "2": (1, 3), "3": (1, 3)}, {"1": 1, "2": 1, "3": 1})
    alone, both = _cells(KD=enough), _cells(KD=enough, BLOT=blot)
    for q in ("q_cells", "q_cells_normalised"):
        assert both.loc["KD", q] == alone.loc["KD", q]
    row = both.loc["BLOT"]
    assert row["too_few_values"] and not both.loc["KD", "too_few_values"]
    numbers = [c for c in both.columns if c.startswith(("d_", "p_", "q_", "chance"))]
    assert row[numbers].isna().all()
