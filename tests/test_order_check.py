"""Tests of ``order_check``: the acquisition-order check beside every stop."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_results import _flat, _nucleus_setup, _updates, _well
from _helpers_strategies import READOUT, _live, _overall_stop, _raster_well
from scenarios import ORDER_COL, SCENARIOS

from morphocoverage import validate_input_tables
from morphocoverage._caveats import is_assumption
from morphocoverage._rank_correlation import EXACT_MAX, smallest_spearman_p, spearman
from morphocoverage.benchmark import AcquisitionOrder
from morphocoverage.evaluator import iter_analysis_groups, restrict_input
from morphocoverage.objectives import RareTarget
from morphocoverage.order_check import (
    MIN_FIELDS,
    NOT_CHECKED,
    RANDOM_SAMPLE_ASSUMPTION,
    RARE_ASSUMPTION,
    OrderCheck,
    check_acquisition_order,
    order_caveat,
)
from morphocoverage.results import Decision
from morphocoverage.sequential import _Acquisition, _in_acquisition_order
from morphocoverage.strategies import RareIncidenceStrategy, ScalarPrecisionStrategy
from morphocoverage.sufficiency import sufficiency_report
from morphocoverage.workflows import Setup, live_session


def test_an_order_check_that_flags_nothing_names_its_threshold_a21():
    check = OrderCheck("area", 20, "order", ("x", "y"), 0.4, 0.037, 0.1, 0.84)
    said = check.caution()
    assert "no trend with acquisition order or spatial autocorrelation flagged at the " in said
    assert "Bonferroni threshold of 0.025 (Spearman p = 0.037; Moran's I permutation p" in said
    assert "no spatial autocorrelation (" not in said


def test_a_field_without_coordinates_keeps_its_place_in_the_extent_covered():
    """Dropped from the list, it moved every later field one place earlier, so the extent
    covered up to a stop took in a field imaged after it."""
    fovs = pd.DataFrame({"position_id": [f"p{i}" for i in range(8)], "order": range(8)})
    fovs["stage_x"] = np.arange(8.0) * 100
    fovs["stage_y"] = 0.0
    cells = pd.DataFrame({"position_id": np.repeat(fovs["position_id"], 3), "area": 1.0})

    def check(missing):
        table = fovs.copy()
        table.loc[missing, ["stage_x", "stage_y"]] = np.nan
        data = validate_input_tables(cells, fovs=table, feature_cols=["area"])
        return check_acquisition_order(data, "area", stage_cols=("stage_x", "stage_y"))

    complete = check([])
    assert complete.extent_share(2) == pytest.approx(2 / 8)
    # The second field lacks its coordinates: the first alone is known to be covered.
    assert check([1]).extent_share(2) == pytest.approx(1 / 8)
    assert check([1]).extent_share(3) == complete.extent_share(3)
    assert check([0]).extent_share(1) is None
    assert check([0]).span() == "stage_x 100 to 700, stage_y 0"


def test_p2_1_live_stops_carry_the_order_caution_and_are_never_vetoed():
    objects, fovs = _raster_well(drift=0.01)
    declared = Setup(
        readout=READOUT, acquisition_order_col="order", stage_cols=("stage_x", "stage_y")
    )
    updates = _live(declared, objects, fovs)
    flagged = [u for u in updates if _overall_stop(u) and u.order_check.trend]
    assert flagged, "the drift must be flagged at some stop"
    summary = " ".join(flagged[0].summary(detail="full").split())
    assert "caution: the field means of intensity trend with acquisition order" in summary
    assert "(a flag, not a veto" in summary
    # The short block states the caution once, and marks the stop to look at (⚠️).
    short = " ".join(flagged[0].summary().split())
    assert short.startswith("⚠️ field ") and "enough here, repeat 1 (planned" in short
    assert short.count("the field means of intensity trend with acquisition order") == 1
    assert "(a flag, not a veto" in short
    # The flag changes no decision: the same rules without columns decide the same.
    plain = _live(Setup(readout=READOUT), objects, fovs)
    assert [[r.without_timing() for r in u.results] for u in updates] == [
        [r.without_timing() for r in u.results] for u in plain
    ]
    # Without either column, every stop states the assumption it rests on.
    stops = [u for u in plain if _overall_stop(u)]
    assert stops and all(u.order_check is None for u in plain)
    assert all(RANDOM_SAMPLE_ASSUMPTION in " ".join(u.summary().split()) for u in stops)
    assert all(RANDOM_SAMPLE_ASSUMPTION in " ".join(u.summary("full").split()) for u in stops)
    # The declaration says so too, and recommends random or dispersed orders.
    line = [s for s in Setup(readout=READOUT).declaration() if s.startswith("Acquisition order")]
    assert RANDOM_SAMPLE_ASSUMPTION in line[0] and "random or dispersed order" in line[0]


def test_p2_2_rare_stop_states_where_the_fields_have_looked():
    objects, fovs = _raster_well(drift=0.0, rare_rows=2)
    rules = (
        ScalarPrecisionStrategy(READOUT, 0.05, "fov", "upper_95"),
        RareIncidenceStrategy(label_col="rare", prior_a=1.0, prior_b=1.0, max_risk=0.3),
    )
    target = RareTarget(
        fov_incidence=0.2, detection_probability=0.8, min_fov_occurrences=1, phenotype="rare"
    )
    setup = Setup(
        readout=READOUT,
        rare=target,
        rare_label="rare",
        rules=rules,
        acquisition_order_col="order",
        stage_cols=("stage_x", "stage_y"),
    )
    updates = _live(setup, objects, fovs)
    rare_stops = [u for u in updates if u.results[1].rule_decision.value == "stop" and u.n_objects]
    early = [
        u
        for u in rare_stops
        if not objects.loc[
            objects["image_file"].isin(
                [v.fov_metadata["image_file"] for v in updates[: updates.index(u) + 1]]
            ),
            "rare",
        ].any()
    ]
    assert early, "the raster must stop the rare rule before it reaches the rare rows"
    line = early[0].results[1].explain(early[0].order_check)
    assert "the fields so far cover the stage at stage_x 0 to 2000, stage_y 0" in line
    assert RARE_ASSUMPTION in line
    # In the report, the share of the stage extent the recorded order had covered.
    report = sufficiency_report(
        objects,
        fovs,
        feature_cols=[READOUT],
        strategies=[rules[1]],
        objective=setup.objective(),
        orders=[AcquisitionOrder.recorded()],
        acquisition_order_col="order",
        readout=READOUT,
        stage_cols=("stage_x", "stage_y"),
    )
    answer = report.enough["answer"].iloc[0]
    # Stopped after the first 5 of 36 fields, one row of a 6 x 6 grid: 5 / 36.
    assert "the 5 fields up to the recorded stop covered 14% of the stage extent" in answer


def test_p3_4_order_check_is_a_pure_function_of_the_fields_seen():
    # Live and replayed prefixes give the same check, at every step of a contract
    # scenario with stage columns (neighbour_correlation), and the permutation
    # p-value does not depend on the order in which the same fields arrived.
    scenario = SCENARIOS["neighbour_correlation"]()
    stage = ("stage_x", "stage_y")
    order_col = ORDER_COL
    setup = Setup(readout="feature_a", acquisition_order_col=order_col, stage_cols=tuple(stage))
    session = live_session(setup)
    data = validate_input_tables(
        scenario.objects, fovs=scenario.fovs, feature_cols=list(setup.columns)
    )
    for group, group_data in iter_analysis_groups(data):
        acquisition = _Acquisition(group_data, _in_acquisition_order(group, group_data, order_col))
        for step, (_, fov) in enumerate(acquisition.ordered.iterrows(), 1):
            mine = scenario.objects["image_file"].eq(fov["image_file"])
            for column in group:
                mine &= scenario.objects[column].eq(fov[column])
            results = session.add_fov(scenario.objects.loc[mine].copy(), fov.to_dict())
            live = session.order_check(results[0].group)
            replayed = check_acquisition_order(
                acquisition.prefix(step), "feature_a", order_col=order_col, stage_cols=stage
            )
            assert live == replayed, (group, step)
        whole = acquisition.prefix(acquisition.n_fovs)
        shuffled = restrict_input(whole, whole.objects, whole.fovs.iloc[::-1])
        a = check_acquisition_order(whole, "feature_a", stage_cols=stage)
        b = check_acquisition_order(shuffled, "feature_a", stage_cols=stage)
        assert (a.moran_i, a.moran_p) == (b.moran_i, b.moran_p)
    # The calibration check no longer claims to reveal neighbour correlation.
    source = Path(__file__).resolve().parents[1] / "src" / "morphocoverage" / "calibration.py"
    assert "one thing the check can reveal" not in source.read_text()


INDEPENDENT = "treats observations as independent: assumes a spatially uniform sample"


def test_caveats_are_stated_once_at_a_stop_and_wait_while_the_objective_continues():
    updates = _updates(_nucleus_setup(), *_well())
    stop = updates[7].summary()
    flat = _flat(stop)
    assert flat.count(RANDOM_SAMPLE_ASSUMPTION) == 1
    assert flat.count(INDEPENDENT) == 1 and "Mean-precision rule, per nucleus, 5% treats" in flat
    assert (
        flat.count("upper limit of the standard error is at most 5% of the mean, not a ±5% bound")
        == 1
    )
    # No order check ran here: that is a caution about these fields (⚠️); the rules'
    # independence of observations and what the standard error's limit is are standing assumptions.
    assert stop.count("⚠️") == 1
    assert "⚠️ The acquisition order was not checked, so every stop treats" in stop
    standing = _flat(stop.split("Assumptions:")[1])
    assert INDEPENDENT in standing and "not a ±5% bound" in standing
    # While the objective says continue no stop is acted on: its caveats wait (the full
    # form states them beside every rule that says stop, as explain does).
    early = updates[0]
    assert "⚠️" not in early.summary()
    assert INDEPENDENT in _flat(early.summary(detail="full"))


def test_a_target_without_a_rule_reads_not_decided_and_a_rare_stop_says_where_it_looked():
    target = RareTarget(
        fov_incidence=0.2, detection_probability=0.8, min_fov_occurrences=1, phenotype="rare"
    )
    objects, fovs = _well(rare_rows=1)
    rules = (
        ScalarPrecisionStrategy(READOUT, 0.05, "fov", "upper_95"),
        RareIncidenceStrategy(label_col="rare", prior_a=1.0, prior_b=1.0, max_risk=0.3),
    )
    common = {"readout": READOUT, "rare": target, "rare_label": "rare"}
    alone = _updates(Setup(rules=rules[:1], **common), objects, fovs)[-1].summary()
    assert alone.startswith(
        "➖ field 16 · MOCK · repeat 1A — not decided: no rule decides the rare"
    )
    assert "rare phenotype ➖ no rule decides it" in _flat(alone)
    staged = Setup(rules=rules, stage_cols=("stage_x", "stage_y"), **common)
    updates = _updates(staged, objects, fovs)
    both = [u for u in updates if all(r.rule_decision is Decision.STOP for r in u.results)]
    assert both
    short = _flat(both[0].summary())
    assert "rare phenotype ✅ enough" in short
    assert "The rare-phenotype stop: the fields so far cover the stage at" in short
    assert short.count(RARE_ASSUMPTION) == 1 and short.count(RANDOM_SAMPLE_ASSUMPTION) == 1


def test_a_stop_rests_on_an_assumption_only_when_the_order_check_ran_and_found_nothing():
    clear = "order check: no trend with acquisition order (Spearman p = 0.4) over 20 fields; " + (
        f"still {RANDOM_SAMPLE_ASSUMPTION}"
    )
    assert is_assumption(order_caveat(clear))
    assert "every stop still treats" in order_caveat(clear)
    flagged = "caution: the field means of a trend with acquisition order (...)"
    assert not is_assumption(order_caveat(flagged)) and order_caveat(flagged) == flagged
    # No check run: a missing declaration is a caution about these data, and says so.
    unchecked = order_caveat(RANDOM_SAMPLE_ASSUMPTION)
    assert not is_assumption(unchecked) and unchecked.startswith(NOT_CHECKED)
    assert not is_assumption(
        order_caveat("not tested: not enough fields to assess (4 with a mean, 5 needed)")
    )


def _checked(means, order=None, positions=None):
    """The check of one field per value of ``means``, in that order unless ``order`` says."""
    fields = [f"f{i}" for i in range(len(means))]
    fovs = pd.DataFrame(
        {"image_file": fields, "order": range(len(means)) if order is None else order}
    )
    if positions is not None:
        fovs[["x", "y"]] = positions
    objects = pd.DataFrame({"image_file": fields, "label_id": 1, "area": means})
    data = validate_input_tables(objects, fovs=fovs, feature_cols=["area"], fov_col="image_file")
    stage = None if positions is None else ("x", "y")
    return check_acquisition_order(data, "area", order_col="order", stage_cols=stage)


@pytest.mark.parametrize("staged", [False, True])
def test_the_fewest_fields_that_can_raise_the_order_caution_are_five(staged):
    """Four fields in perfect order gave p = 0 (scipy's approximation) and raised the caution;
    the exact p-value is 2/24, above the threshold whatever the fields hold."""
    assert smallest_spearman_p(np.arange(4), np.arange(4)) == pytest.approx(2 / 24)
    row = np.column_stack([np.arange(5.0), np.zeros(5)]) if staged else None
    for n in range(1, MIN_FIELDS):
        few = _checked(np.arange(1.0, n + 1), positions=None if row is None else row[:n])
        assert not few.flagged and few.spearman_p is None and few.moran_p is None
        said = few.caution()
        assert said.startswith(f"not tested: not enough fields to assess ({n} with a mean, 5 ")
        assert "no trend" not in said and "no spatial" not in said
        assert not is_assumption(order_caveat(said))
    five = _checked(np.arange(1.0, 6.0), positions=row)
    assert MIN_FIELDS == 5 and five.trend and five.spearman_p == pytest.approx(2 / 120)
    assert five.level == (0.025 if staged else 0.05)
    assert _checked(np.arange(5.0, 0.0, -1), positions=row).spearman_p == five.spearman_p


def test_random_fields_raise_the_order_caution_in_about_alpha_of_wells_or_fewer():
    """Every order of the fields, so the rate is exact: 8.3% of wells of 5 fields before."""
    orders = itertools.permutations([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.mean([_checked(means).flagged for means in orders]) == pytest.approx(2 / 120)
    six = [spearman(np.arange(6), np.array(o))[1] for o in itertools.permutations(range(6))]
    assert np.mean(np.array(six) < 0.05) == pytest.approx(24 / 720)


def test_ties_that_leave_no_order_to_flag_are_not_read_as_no_trend():
    # One field apart from four alike: |rho| is at most 0.71 and p at least 2/5.
    tied = _checked([1.0, 1.0, 1.0, 1.0, 2.0])
    assert tied.spearman_p == tied.spearman_smallest_p == pytest.approx(2 / 5)
    assert not tied.trend_assessable and not tied.flagged
    said = tied.caution()
    assert "not enough fields to assess a trend with acquisition order" in said
    assert "p cannot be below 0.4, and the threshold is 0.05" in said and "no trend" not in said
    # One pair of ties at 5 fields: p = 4/120 can pass 0.05, not the 0.025 of two tests.
    means = [1.0, 1.0, 2.0, 3.0, 4.0]
    assert _checked(means).trend and _checked(means).spearman_p == pytest.approx(4 / 120)
    both = _checked(means, positions=np.column_stack([np.arange(5.0), np.zeros(5)]))
    assert both.level == 0.025 and not both.trend_assessable
    assert "no spatial autocorrelation" in both.caution() or both.autocorrelated
    # An assessable trend that is not flagged is still reported with its p-value.
    clear = _checked([1.0, 3.0, 2.0, 5.0, 4.0, 1.5])
    assert clear.trend_assessable and "no trend with acquisition order" in clear.caution()


def test_an_order_or_readout_that_cannot_be_ranked_is_not_tested():
    varying = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0]
    for means, order, why in (
        (varying, [1.0] * 6, "the acquisition order does not vary"),
        (varying, [1.0, 2.0, np.nan, 4.0, 5.0, 6.0], "some fields have no acquisition order"),
        ([0.1, 0.1, 0.1 + 1e-17, 0.1, 0.1 + 2e-17, 0.1], None, "the field means do not vary"),
        ([0.3, 0.1 + 0.2, 0.3, 0.3, 0.1 + 0.2, 0.3], None, "the field means do not vary"),
        ([1.0, np.nan, 2.0, 3.0, np.nan, 4.0], None, "assess (4 with a mean, 5 needed)"),
    ):
        check = _checked(means, order)
        assert check.spearman_p is None and not check.flagged
        assert why in check.caution() and "no trend" not in check.caution()
    missing = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    assert all(np.isnan(v) for v in spearman(missing, np.arange(6.0)))


def test_a_test_that_cannot_run_leaves_the_whole_level_to_the_other():
    """Four located fields of ten: Moran's I is not run (no layout of 4 can be flagged), so the
    trend is held to 0.05, not 0.025, and p = 0.048 raises the caution."""
    means = [2.0, 1.0, 9.0, 4.0, 3.0, 8.0, 5.0, 7.0, 6.0, 10.0]
    row = np.column_stack([np.arange(10.0), np.zeros(10)])
    few = row.copy()
    few[4:] = np.nan
    check = _checked(means, positions=few)
    assert check.moran_p is None and check.level == 0.05
    [reason] = check.reasons
    assert reason.startswith("not enough fields to assess spatial autocorrelation (4 with a mean")
    assert 0.025 < check.spearman_p < 0.05 and check.trend
    # Beside a Moran test that ran, the same trend is held to 0.025 and not flagged.
    few[4] = row[4]
    five = _checked(means, positions=few)
    assert five.moran_p is not None and five.level == 0.025 and not five.trend
    # Neither a constant nor a missing order counts as a test beside Moran's I.
    for order in ([1.0] * 10, [np.nan, *range(1, 10)]):
        alone = _checked(means, order, positions=row)
        assert alone.spearman_p is None and alone.moran_p is not None and alone.level == 0.05


def test_the_approximation_takes_over_close_to_the_exact_p_value():
    """One field above ``EXACT_MAX`` scipy's p-value is close to the exact one: within
    0.01 below p = 0.1, and 0.017 anywhere (every pairing of 9 enumerated)."""
    n = EXACT_MAX + 1
    x = np.arange(n)
    orders = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    squares = ((orders - x) ** 2).sum(axis=1)
    rhos = np.abs(1 - 6 * squares / (n * (n**2 - 1)))
    rng = np.random.default_rng(1)
    for noise in (1.0, 2.0, 3.0, 4.0, 6.0):
        rho, p = spearman(x, x + rng.normal(0, noise, n))
        exact = np.mean(rhos >= abs(rho) - 1e-9)
        assert p == pytest.approx(exact, abs=0.01 if exact < 0.1 else 0.017)
