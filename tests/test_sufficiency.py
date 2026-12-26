"""Tests for the retrospective sufficiency report."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers_retrospective import _two_group_tables
from _helpers_strategies import (
    PERMUTED_NINE,
    READOUT,
    _flat,
    _named_scenario_report,
    _raster_well,
    _report_both_orders,
)
from _helpers_sufficiency import PERMUTED, POPULATION, _novel_acquisition
from _helpers_tables import _four_cell_tables
from _helpers_workflows import _scenario_report
from scenarios import FEATURE_COLS, ORDER_COL, SCENARIOS

import morphocoverage.sufficiency as sufficiency_module
from morphocoverage import (
    FixedFOVStrategy,
    FixedObjectStrategy,
    ObjectiveConfig,
    SamplingObjective,
    ScalarPrecisionStrategy,
    run_strategies,
    sufficiency_text,
)
from morphocoverage._caveats import is_assumption
from morphocoverage._rule_tallies import rule_tallies
from morphocoverage._style import CAUTION
from morphocoverage._wording import fields as fields_text
from morphocoverage.benchmark import AcquisitionOrder
from morphocoverage.bounds import upper_bound
from morphocoverage.order_check import RANDOM_SAMPLE_ASSUMPTION
from morphocoverage.policies import EffortPolicy, ThresholdPolicy
from morphocoverage.retrospective import microscopist_report
from morphocoverage.strategies import DescriptorPlateauStrategy, SupportNoveltyEstimator
from morphocoverage.strategies.base import SamplingStrategy
from morphocoverage.strategies.baselines import FixedAreaStrategy, ImagedAreaEstimator
from morphocoverage.strategies.rare_planning import fovs_to_detect
from morphocoverage.sufficiency import sufficiency_report
from morphocoverage.sufficiency_short import met_count
from morphocoverage.sufficiency_tables import _quantile, is_effort_rule
from morphocoverage.sufficiency_text import novelty_definition


def _report(scenario, strategies, orders=PERMUTED, **kwargs):
    built = SCENARIOS[scenario]()
    return sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=strategies,
        objective=POPULATION,
        orders=orders,
        **kwargs,
    )


def test_verdicts_match_the_strategies_on_the_full_acquisition():
    built = SCENARIOS["homogeneous"]()
    strategies = [FixedFOVStrategy(5), ScalarPrecisionStrategy("feature_a", 0.001, "fov", "point")]
    report = _report("homogeneous", strategies)
    direct = run_strategies(
        built.objects,
        fovs=built.fovs,
        strategies=strategies,
        feature_cols=list(FEATURE_COLS),
        objective=POPULATION,
    )
    assert list(report.final["verdict"]) == [r.decision.value for r in direct]
    assert list(report.final["n_fovs"]) == [20, 20]
    assert report.final["q.averaging_cv"].iloc[1] == pytest.approx(
        direct[1].evidence.value("averaging_cv")
    )


def test_stop_points_and_spare_fovs_follow_the_replay():
    stops = _report("homogeneous", [FixedFOVStrategy(6)]).stops.iloc[0]
    assert (stops["acquired_fovs"], stops["orders"], stops["never_stopped"]) == (20, 5, 0)
    assert stops["stop_fov_median"] == stops["stop_fov_p10"] == stops["stop_fov_p90"] == 6
    assert stops["spare_fovs_median"] == 14


def test_criteria_never_met_are_counted_and_have_no_stop_point():
    stops = _report("homogeneous", [FixedFOVStrategy(10**6)]).stops.iloc[0]
    assert stops["never_stopped"] == 5
    assert stops["stop_fov_median"] is None and stops["spare_fovs_median"] is None
    final = _report("homogeneous", [FixedFOVStrategy(10**6)]).final.iloc[0]
    assert final["verdict"] == "continue"


def test_variants_of_one_strategy_stay_apart():
    report = _report("homogeneous", [FixedFOVStrategy(3), FixedFOVStrategy(9)])
    assert report.stops["config_id"].nunique() == 2
    assert sorted(report.stops["stop_fov_median"]) == [3, 9]
    assert set(report.final["strategy"]) == {"fixed_fov"}


def test_analysis_groups_are_reported_separately():
    report = _report("condition_repeat_groups", [FixedFOVStrategy(2)])
    assert len(report.final) == len(report.stops) == 4
    assert {"condition", "biological_repeat"} <= set(report.stops.columns)
    assert set(report.stops["acquired_fovs"]) == {8}


def test_the_recorded_order_needs_an_order_column():
    with pytest.raises(ValueError, match="acquisition_order_col"):
        _report("homogeneous", [FixedFOVStrategy(3)], orders=[AcquisitionOrder.recorded()])
    recorded = _report(
        "homogeneous",
        [FixedFOVStrategy(3)],
        orders=[AcquisitionOrder.recorded()],
        acquisition_order_col=ORDER_COL,
    )
    assert recorded.stops["orders"].iloc[0] == 1


@pytest.mark.parametrize("strategies, orders", [([], PERMUTED), ([FixedFOVStrategy(3)], [])])
def test_empty_inputs_are_refused(strategies, orders):
    with pytest.raises(ValueError):
        _report("homogeneous", strategies, orders=orders)


@pytest.mark.parametrize("groups", [[], ["condition", "biological_repeat"]])
@pytest.mark.parametrize("novelty", [None, SupportNoveltyEstimator(0.5, 1, None, 2, 3)])
def test_an_acquisition_without_fovs_is_refused_whatever_its_groups(groups, novelty):
    """#128: zero FOV rows raised a KeyError or 'No objects to concatenate' with group columns."""
    fovs = pd.DataFrame({c: pd.Series([], dtype=str) for c in ["position_id", *groups]})
    objects = fovs.assign(a=pd.Series([], dtype=float))
    with pytest.raises(ValueError, match="at least one acquired FOV"):
        sufficiency_report(
            objects,
            fovs,
            feature_cols=["a"],
            strategies=[] if novelty else [FixedFOVStrategy(3)],
            objective=POPULATION,
            orders=PERMUTED,
            novelty=novelty,
            fov_col="position_id",
        )


def test_a_rules_standing_assumption_is_not_called_a_caution():
    """#139: the plateau rule's standing assumption read "Caution:" in the answer column."""
    from morphocoverage._caveats import assumption
    from morphocoverage.strategies import DescriptorPlateauStrategy
    from morphocoverage.sufficiency_text import _enough_answer

    rule = DescriptorPlateauStrategy("feature_a", 0.05, 3, ORDER_COL)
    answer = _report("homogeneous", [rule]).enough["answer"].iloc[0]
    assert "Caution" not in answer and " The tolerance bounds how much the descriptors" in answer
    row = {
        "strategy": "custom",
        "config_id": "c",
        "policies": "",
        "n_fovs": 5,
        "verdict": "continue",
        "warning_list": ("measured here", assumption("true of every dataset")),
    }
    assert _enough_answer(row, []).endswith(" Caution: measured here. True of every dataset.")


def test_without_a_fov_table_the_recorded_order_is_read_from_the_observations():
    """Guards against the rebuilt FOV table dropping the declared order column the
    observations hold (``fovs is missing required columns: ['order']``): each field's one
    order value is carried; an order that varies within a field is refused."""
    objects, fovs = _novel_acquisition()
    order = {f: i for i, f in enumerate(fovs["image_file"][::-1])}
    objects["order"] = objects["image_file"].map(order)
    settings = {
        "feature_cols": ["a", "b"],
        "strategies": [FixedFOVStrategy(3)],
        "objective": POPULATION,
        "orders": [AcquisitionOrder.recorded()],
        "acquisition_order_col": "order",
    }
    with pytest.warns(UserWarning, match="no FOV table was given"):
        rebuilt = sufficiency_report(objects, None, **settings)
    given = sufficiency_report(
        objects,
        fovs[fovs["image_file"].isin(objects["image_file"])].assign(
            order=lambda t: t["image_file"].map(order)
        ),
        **settings,
    )
    pd.testing.assert_frame_equal(rebuilt.stops, given.stops)
    objects.loc[0, "order"] = 99
    with (
        pytest.raises(ValueError, match=r"\['order'\] vary within a field"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        sufficiency_report(objects, None, **settings)


@pytest.mark.parametrize("novelty_cols", [None, ["a"]])
@pytest.mark.parametrize("rebuilt", [True, False])
def test_both_validated_inputs_carry_whether_the_fov_table_was_rebuilt(rebuilt, novelty_cols):
    """Guards against the rebuilt flag lost on either input: the rules' and novelty's."""
    objects, fovs = _novel_acquisition()
    columns = {"feature_cols": ["a", "b"], "fov_col": None, "group_cols": None}
    columns["observation_unit"] = None
    seen = fovs[fovs["image_file"].isin(objects["image_file"])]
    data, novelty_data, _ = sufficiency_module._validated(
        objects, seen, columns, novelty_cols, rebuilt
    )
    assert data.fovs_from_observations is rebuilt
    assert novelty_data.fovs_from_observations is rebuilt


def test_readable_criteria_state_the_threshold_direction():
    report = _report("homogeneous", [ScalarPrecisionStrategy("feature_a", 0.001, "fov", "point")])
    assert report.enough["settings"].iloc[0] == "averaging_cv <= 0.001"
    assert report.enough["sampled_enough"].iloc[0] in {"yes", "no"}
    assert report.next_fov.empty and report.new_observations.empty


def test_the_rule_counts_say_how_many_groups_were_judged() -> None:
    # B19: "0 of 40 (1 not defined)" hid 12 groups with too few fields to judge.
    tally = {"met": 0, "groups": 40, "undefined": 1, "waiting": 12}
    assert met_count(tally) == "0 of 27 judged; 12 too few fields; 1 undefined"
    assert met_count({"met": 3, "groups": 4, "undefined": 0, "waiting": 0}) == "3 of 4"
    assert met_count({"met": 0, "groups": 4, "undefined": 0, "waiting": 4}, "group") == (
        "none judged; 4 too few fields"
    )
    # e01: three fields per group, too few for the per-field bootstrap bound in every group.
    text = _scenario_report("e01_two_repeats").summary("full")
    row = next(line for line in text.splitlines() if "mean-precision rule, per field, 5%  " in line)
    assert "none judged; 4 too few fields" in row
    assert " 0 of 4 " not in row


def test_e9_one_replayed_order_is_singular():
    objects, fovs = _two_group_tables()
    report = sufficiency_report(
        objects,
        fovs,
        feature_cols=["a"],
        strategies=[FixedFOVStrategy(3)],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
    )
    answers = " ".join(report.enough["answer"])
    assert "in the random order, first met after" in answers and "1 orders" not in answers
    for detail in ("short", "full"):
        assert "1 orders" not in report.summary(detail=detail)
    assert "1 random order: median" in report.summary(detail="full")


def test_e5_effort_rules_are_recognised_by_their_structure():
    area = FixedAreaStrategy(50_000.0, "area_um2")
    assert is_effort_rule(area) and is_effort_rule(FixedObjectStrategy(10))
    assert is_effort_rule(FixedFOVStrategy(3))
    # An effort policy under any name is an effort rule; a threshold on a quantity
    # whose settings read like one is not.
    assert is_effort_rule(SamplingStrategy([], [EffortPolicy("n_fovs", 3)], name="my_rule"))
    lookalike = SamplingStrategy(
        [ImagedAreaEstimator("area_um2")], [ThresholdPolicy("imaged_area", 3.0)], name="n_area"
    )
    assert not is_effort_rule(lookalike)
    report = _report_both_orders("unequal_fov_area", [area])
    answer = report.enough["answer"].iloc[0]
    assert answer.startswith("fixed imaged area 50000 (fixed_area: imaged_area >= 50000; config ")
    assert "): its target was reached" in answer
    short = " ".join(report.summary().split())  # the short form wraps its lines
    assert "Fixed imaged area 50000: a fixed amount of effort reaching its target" in short


def test_e17_the_docstring_gives_the_stop_as_a_median_and_range():
    assert "a median of 11 FOVs, up to 23" in sufficiency_module.__doc__


def test_e18_a_rule_that_cannot_be_judged_yet_says_why():
    built = SCENARIOS["condition_repeat_groups"]()
    fovs = built.fovs
    small = fovs[(fovs.condition == "control") & (fovs.biological_repeat == "R1")].image_file.iloc[
        2:
    ]
    fovs = fovs[~fovs.image_file.isin(small)]
    objects = built.objects[built.objects.image_file.isin(fovs.image_file)]
    report = sufficiency_report(
        objects,
        fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[FixedFOVStrategy(3)],
        objective=POPULATION,
        orders=PERMUTED_NINE[:1],
        novelty=SupportNoveltyEstimator(3.0, 1, None, 3, 3),
        novelty_target=0.3,
    )
    answers = report.enough.set_index("criterion")["answer"]
    novelty = answers["support_novelty"].iloc[0]
    assert "no, not met by the 2 acquired FOVs (it cannot be judged yet: fewer than 3" in novelty
    assert "cannot be judged" not in answers["fixed_fov"].iloc[0]


def test_j12_sufficiency_text_names_its_shared_private_names():
    assert "Shared-private: ``_policies``" in sufficiency_text.__doc__


def test_j8_the_pooled_group_label_and_feature_list_use_the_shared_wording():
    novelty = SupportNoveltyEstimator(1.0, 1, None, 3, 1)
    text = novelty_definition(novelty, ["a", "b", "c", "d", "e"])
    assert "on 5 features (a, b, c and 2 more)" in text
    report = _report_both_orders("homogeneous", [FixedFOVStrategy(3)], group_cols=[])
    # The pooled group is named once, by the shared style (``_style.group_label``).
    assert "\n\nall fields (pooled) — 20 fields acquired:\n" in report.summary(detail="full")


def test_p4_2_report_stop_lines_carry_the_order_check():
    objects, fovs = _raster_well(drift=0.01)
    rules = [ScalarPrecisionStrategy(READOUT, 0.05, "fov", "upper_95")]
    common = {
        "feature_cols": [READOUT],
        "strategies": rules,
        "objective": ObjectiveConfig(SamplingObjective.POPULATION),
        "orders": [AcquisitionOrder.recorded()],
        "acquisition_order_col": "order",
    }
    checked = sufficiency_report(objects, fovs, readout=READOUT, **common)
    answer = checked.enough["answer"].iloc[0]
    assert checked.enough["sampled_enough"].iloc[0] == "yes"  # flagged, not vetoed
    assert "Caution: the field means of intensity trend with acquisition order" in answer
    plain = sufficiency_report(objects, fovs, **common).enough["answer"].iloc[0]
    assert f"The stop {RANDOM_SAMPLE_ASSUMPTION}." in plain


def _wells_table():
    rng = np.random.default_rng(4)
    rows, fields = [], []
    for well in ("A", "B", "C"):
        for j in range(8):
            name = f"{well}{j}"
            fields.append(
                {
                    "condition": "c",
                    "biological_repeat": "R1",
                    "technical_repeat": well,
                    "position_id": name,
                }
            )
            for x, y in rng.normal(size=(15, 2)):
                rows.append(
                    {"condition": "c", "biological_repeat": "R1", "technical_repeat": well}
                    | {"position_id": name, "a": x, "b": y}
                )
    return pd.DataFrame(rows), pd.DataFrame(fields)


def test_p3_8_a_group_pooling_technical_repeats_bounds_their_share():
    objects, fovs = _wells_table()
    report = sufficiency_report(
        objects,
        fovs,
        feature_cols=["a", "b"],
        strategies=[],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
        novelty=SupportNoveltyEstimator(3.0, 1, None, 5, 3),
        group_cols=["condition", "biological_repeat"],
    )
    row = report.next_fov.iloc[0]
    assert row["technical_repeats"] == 3
    assert row["unseen_state_max_technical_share"] == pytest.approx(upper_bound(0, 3, 0.95))
    assert "Fields of one technical repeat are not independent of each other" in row["answer"]
    per_well = sufficiency_report(
        objects,
        fovs,
        feature_cols=["a", "b"],
        strategies=[],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
        novelty=SupportNoveltyEstimator(3.0, 1, None, 5, 3),
    )
    assert "technical repeat are not" not in " ".join(per_well.next_fov["answer"])


def test_p9_8_sufficiency_report_runs_its_replays_on_n_jobs_with_identical_answers():
    built = SCENARIOS["homogeneous"]()
    arguments = {
        "feature_cols": list(FEATURE_COLS),
        "strategies": [ScalarPrecisionStrategy("feature_a", 0.05, "fov", "upper_95")],
        "objective": ObjectiveConfig(SamplingObjective.POPULATION),
        "orders": [AcquisitionOrder.permuted(s) for s in range(3)],
    }
    serial = sufficiency_report(built.objects, built.fovs, **arguments)
    parallel = sufficiency_report(built.objects, built.fovs, n_jobs=2, **arguments)
    pd.testing.assert_frame_equal(serial.stops, parallel.stops)
    assert serial.summary() == parallel.summary()
    assert "stop_fov_median_mc_se" in serial.stops.columns


DISTRIBUTION = ObjectiveConfig(SamplingObjective.DISTRIBUTION)


def test_e9_stop_counts_are_never_interpolated_or_rounded_away():
    assert _quantile(np.array([2.0, 3.0]), 0.9) == 3.0
    assert _quantile(np.array([]), 0.9) is None
    assert fields_text(2.5) == "2.5 fields" and fields_text(6.0) == "6 fields"


def _few_report(confidence, min_other_fovs):
    objects, fovs = _novel_acquisition(n_fovs=40, state_fovs=(3, 4, 20, 21), outlier_fovs=())
    # Two states, each shared by two neighbouring FOVs (3 and 4, 20 and 21): recurrent,
    # not new, under min_other_fovs=1 (a state in one FOV only is new, not "seen in few").
    shifted = objects["image_file"].isin(["f4", "f21"]) & (objects["a"] > 15)
    objects.loc[shifted, ["a", "b"]] -= 5.0
    return sufficiency_report(
        objects,
        fovs,
        feature_cols=["a", "b"],
        strategies=[],
        objective=DISTRIBUTION,
        orders=[AcquisitionOrder.permuted(0)],
        novelty=SupportNoveltyEstimator(0.5, min_other_fovs, None, 2, 3, confidence=confidence),
        few_fovs=3,
    )


def test_e3_e6_e7_rare_state_sentences_follow_the_settings():
    report = _few_report(0.8, 1)
    row, answer = report.next_fov.iloc[0], report.next_fov["answer"].iloc[0]
    # E6: the zero-success bound at 80% is about 1.6 / k, not 3 / k.
    assert "about 1.6 / 41" in answer and "3 / 41" not in answer
    # E7: with min_other_fovs=1 a recurrent state is in 2 or more FOVs.
    assert "(a state seen in 2 to 3 FOVs;" in answer
    # E3: the pooled incidence is not the incidence of each state.
    assert row["fovs_to_see_fewest"] == fovs_to_detect(2 / 41, 0.8, 1)
    assert row["fovs_to_see_fewest"] > row["fovs_to_see_again"]
    assert f"one seen in only 2 FOVs needs about {row['fovs_to_see_fewest']}" in answer
    answer = _few_report(0.95, 2).next_fov["answer"].iloc[0]
    assert "about 3 / 41" in answer and "(a state seen in 3 FOVs;" in answer


def test_sufficiency_summary_works_without_a_novelty_definition():
    # With group columns and no novelty, the next-FOV table is empty and has no
    # group columns; summary() raised KeyError('condition').
    built = SCENARIOS["homogeneous"]()
    report = sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[FixedFOVStrategy(5)],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
    )
    text = report.summary(detail="full")
    assert "control · repeat R1 — " in text
    assert "Analysis groups: condition · biological repeat." in text
    assert "Each rule by its own threshold" in text and "One more field" not in text
    assert "One more field" not in report.summary()


def test_a_fixed_rule_reports_a_reached_target_and_a_threshold_rule_a_met_threshold():
    from morphocoverage import ScalarPrecisionStrategy

    built = SCENARIOS["homogeneous"]()
    report = sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[
            FixedFOVStrategy(5),
            ScalarPrecisionStrategy("feature_a", 0.05, "fov", "point"),
        ],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
    )
    answers = report.enough.set_index("criterion")["answer"]
    assert "its target was reached by the 20 acquired FOVs" in answers["fixed_fov"]
    assert "yes, its threshold was met by the 20 acquired FOVs" in answers["scalar_precision_fov"]
    assert "yes, met by" not in report.summary()


def test_sufficiency_report_refusals():
    objects, fovs = _four_cell_tables()
    asked = {
        "feature_cols": ["area"],
        "strategies": [FixedFOVStrategy(2)],
        "objective": POPULATION,
        "orders": [AcquisitionOrder.permuted(0)],
    }
    with pytest.raises(TypeError) as error:
        sufficiency_report(objects, fovs, **asked, novelty_cols=[])
    assert str(error.value) == "novelty_cols must be a non-empty sequence of column names"
    with pytest.raises(ValueError) as error:
        sufficiency_report(objects, fovs, **asked, few_fovs=3)
    assert str(error.value) == "few_fovs needs a novelty definition"
    with pytest.raises(ValueError) as error:
        sufficiency_report(objects, fovs.assign(_report_row_order=0), **asked)
    assert str(error.value) == "the FOV table already has a column '_report_row_order'"


def test_a_rules_standing_warning_does_not_count_as_a_caution_about_the_data():
    report = _named_scenario_report(
        "homogeneous",
        [DescriptorPlateauStrategy("feature_a", 50.0, 3, "acquisition_order")],
        readout="feature_a",
        stage_cols=("stage_x", "stage_y"),
    )
    warnings = [w for texts in report.final["warning_list"] for w in texts]
    assert warnings and all(is_assumption(w) for w in warnings)
    assert all(t["warned"] == 0 for t in rule_tallies(report))
    section = microscopist_report(sufficiency=report).short["enough"]
    tolerance = "the tolerance bounds how much the descriptors changed"
    assert _flat(section).count(tolerance.capitalize()[:30]) + _flat(section).count(tolerance) == 1
    assert tolerance not in "\n".join(
        line for line in section.splitlines() if line.lstrip().startswith(CAUTION)
    )
