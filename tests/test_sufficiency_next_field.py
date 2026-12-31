"""The sufficiency report's second question: would one more field show something new?"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _helpers_sufficiency import PERMUTED, POPULATION, _novel_acquisition
from scenarios import FEATURE_COLS, SCENARIOS

from morphocoverage import (
    FixedFOVStrategy,
    ScalarPrecisionStrategy,
)
from morphocoverage._caveats import is_assumption
from morphocoverage.benchmark import AcquisitionOrder
from morphocoverage.bounds import upper_bound
from morphocoverage.strategies import SupportNoveltyEstimator
from morphocoverage.strategies.rare_planning import fovs_to_detect
from morphocoverage.sufficiency import CalibrationSettings, sufficiency_report
from morphocoverage.sufficiency_short import _novelty_lines
from morphocoverage.sufficiency_text import _next_fov_answer, novelty_definition
from morphocoverage.transforms import Standardize

NOVELTY = SupportNoveltyEstimator(0.5, 1, None, 2, 3)


def _novelty_report(strategies=(), **kwargs):
    objects, fovs = _novel_acquisition()
    return sufficiency_report(
        objects,
        fovs,
        feature_cols=["a", "b"],
        strategies=list(strategies),
        objective=POPULATION,
        orders=PERMUTED,
        novelty=NOVELTY,
        **kwargs,
    )


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"strategies": [FixedFOVStrategy(3)]},
        {"strategies": [FixedFOVStrategy(3)], "novelty_cols": ["a"]},
        {"calibration": CalibrationSettings((6,), 5, 0)},
    ],
    ids=["novelty only", "with a rule", "novelty columns", "calibration"],
)
def test_without_a_fov_table_the_fields_without_observations_are_unknown(settings):
    """Guards against a direct call without a FOV table failing on ``None`` before the
    validator rebuilt the table (``AttributeError``), as the CHANGELOG says it is supported:
    rebuilt, ``next_fov`` counts the fields with observations, its empty count ``<NA>``
    beside its scope, never 0, and the rebuilt rows give no recorded order."""
    objects, _ = _novel_acquisition()
    with pytest.warns(UserWarning, match="no FOV table was given"):
        report = sufficiency_report(
            objects,
            None,
            feature_cols=["a", "b"],
            objective=POPULATION,
            orders=PERMUTED,
            novelty=NOVELTY,
            **{"strategies": [], **settings},
        )
    row = report.next_fov.iloc[0]
    assert row["fovs_imaged"] == 12  # the 13th, empty, field is not in the observations
    assert pd.isna(row["fovs_without_observations"])
    assert row["acquisition_scope"] == "fields with observations"
    assert bool(row["fovs_from_observations"]) is True
    assert report.fovs_from_observations is True
    text = report.summary()
    assert " ".join(text.split()).startswith("The FOV table was rebuilt from the observations")
    if settings.get("strategies"):
        assert len(report.final) and len(report.stops)
        # Never "acquired" where the fields acquired are unknown (#731).
        (answer,) = report.enough["answer"].iloc[:1]
        assert "reached by the 12 FOVs with observations" in answer
        assert "acquired" not in answer
        assert set(report.enough["acquisition_scope"]) == {"fields with observations"}
        assert "met with the fields that hold observations" in text
        assert "met with the fields acquired" not in text
    with pytest.raises(ValueError, match="the recorded order needs acquisition_order_col"):
        sufficiency_report(
            objects,
            None,
            feature_cols=["a", "b"],
            strategies=[FixedFOVStrategy(3)],
            objective=POPULATION,
            orders=[AcquisitionOrder.recorded()],
        )


def test_next_fov_chance_counts_fovs_with_enough_new_cells():
    report = _novelty_report()
    row = report.next_fov.iloc[0]
    # Two of 13 acquired FOVs (one empty) hold a 3-cell state no other FOV shows;
    # the single odd cell does not count.
    assert (row["fovs_imaged"], row["fovs_with_new"]) == (13, 2)
    assert row["chance_new"] == pytest.approx(2 / 13)
    assert row["chance_new_at_most"] == pytest.approx(upper_bound(2, 13, 0.95))
    assert pd.isna(row["extra_fovs_if_nothing_new"])
    assert report.enough.empty and report.calibration.empty


def test_a_target_beyond_the_projection_range_is_said_not_a_crash():
    """#136: a target 100000 more FOVs cannot reach left None, and the answer raised TypeError."""
    report = _novelty_report(novelty_target=1e-6)
    row = report.next_fov.iloc[0]
    assert pd.isna(row["extra_fovs_to_rule_out_target"])
    assert pd.isna(row["extra_fovs_if_nothing_new"])
    assert row["answer"].count("more than 100,000 more FOVs") == 2
    assert "more than 100,000 more fields" in " ".join(report.summary("full").split())


def test_new_observations_lists_only_cells_of_new_fovs_without_features():
    new = _novelty_report().new_observations
    assert sorted(new["image_file"].unique()) == ["f3", "f7"] and len(new) == 6
    assert not {"a", "b"} & set(new.columns) and "label_id" in new.columns


def test_a_target_gives_fovs_still_needed_and_a_criterion():
    report = _novelty_report(novelty_target=0.2)
    row = report.next_fov.iloc[0]
    needed = int(row["extra_fovs_if_nothing_new"])
    assert upper_bound(2, 13 + needed, 0.95) <= 0.2 < upper_bound(2, 12 + needed, 0.95)
    # 2 of 13 is below 20%, so the bound falls below it at the current rate too, later.
    assert row["extra_fovs_at_current_rate"] >= needed
    criterion = report.enough.iloc[0]
    assert criterion["criterion"] == "support_novelty"
    assert criterion["settings"] == "lofo_novel_fov_upper <= 0.2"
    assert criterion["sampled_enough"] == "no"


def test_summary_answers_both_questions_in_words():
    report = _novelty_report(
        [FixedFOVStrategy(5)],
        novelty_target=0.2,
        calibration=CalibrationSettings((6,), 10, 0),
    )
    # The sentences, one per group and rule, are the answer columns.
    answers = "\n".join([*report.enough["answer"], *report.next_fov["answer"]])
    assert "fixed_fov" in answers and "its target was reached by the 13 acquired FOVs" in answers
    assert "Chance: 15% (nominal 95% upper bound" in answers and "2 of 13 FOVs" in answers
    assert "Check on this dataset: predicting from 6 random FOVs" in answers
    # The summaries give both answers: the rules in a table, the next field in a few lines.
    for detail in ("short", "full"):
        text = " ".join(report.summary(detail=detail).split())
        assert "Each rule by its own threshold" in text and "One more field:" in text
        assert "fixed 5 fields" in text and "target reached" in text
    # The exact definition of new is in the full form; the short one says it in one line.
    short = " ".join(report.summary().split())
    assert "'New': at least 3 similar cells that no other field shows" in short
    full = " ".join(report.summary(detail="full").split())
    assert "'New' means a cluster of at least 3 similar observations" in full
    assert "with no other FOV within distance 0.5" in full
    assert "chance 15% (nominal 95% bound" in full and "2 of 13 fields" in full
    assert "Check on this dataset: from 6 random fields" in full
    assert list(report.calibration["fovs_imaged"]) == [6]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategies": [], "novelty": None},
        {"novelty": None, "novelty_target": 0.1},
        {"novelty_target": 1.0},
        {"novelty": None, "calibration": CalibrationSettings((5,), 5, 0)},
        {"novelty": "support_novelty"},
    ],
)
def test_inconsistent_questions_are_refused(kwargs):
    objects, fovs = _novel_acquisition()
    settings = {"strategies": [FixedFOVStrategy(3)], "novelty": NOVELTY, **kwargs}
    with pytest.raises((TypeError, ValueError)):
        sufficiency_report(
            objects,
            fovs,
            feature_cols=["a", "b"],
            objective=POPULATION,
            orders=PERMUTED,
            **settings,
        )


def test_the_report_states_what_the_fovs_rule_out():
    # Rule of three: a state absent from all k FOVs is in at most
    # 1 - 0.05 ** (1 / k) of FOVs at 95%, whatever else was new (entry 3 of
    # docs/developer/preliminary_findings.md shows why this must be said explicitly).
    report = _novelty_report(novelty_target=0.2)
    row = report.next_fov.iloc[0]
    assert row["unseen_state_max_frequency"] == pytest.approx(1 - 0.05 ** (1 / 13))
    needed = int(row["extra_fovs_to_rule_out_target"])
    assert upper_bound(0, 13 + needed, 0.95) <= 0.2 < upper_bound(0, 12 + needed, 0.95)
    answer = report.next_fov["answer"].iloc[0]
    assert "is in at most 21% of FOVs (95% confidence, about 3 / 13)" in answer
    assert "Rarer states can remain." in answer
    assert "To rule out unseen states in more than 20% of FOVs: at least 1 more FOV" in answer
    assert "To bring the nominal 95% bound for the next FOV below 20%" in answer
    short = " ".join(report.summary().split())
    assert "is in at most 21% of fields (95% confidence); rarer states can remain" in short
    # The projections are in the full form; the short form points there.
    assert "To rule out unseen states" not in short
    assert "or bring the next-field bound below 20%, is in the full report" in short
    full = " ".join(report.summary(detail="full").split())
    assert "Not yet seen: at most 21% of fields (95% confidence, about 3 / 13)" in full
    assert "at least 1 more field with nothing new to rule out unseen states" in full
    # Without a target the statement is still made, without the extra FOVs.
    plain = _novelty_report()
    assert pd.isna(plain.next_fov["extra_fovs_to_rule_out_target"].iloc[0])
    assert "Not yet seen:" in plain.summary() and "To rule out" not in plain.summary()


def test_novelty_cols_keep_the_definition_of_new_apart_from_the_readout():
    # The rules read the readout; "new" is judged on the declared features only, and the
    # definition names them. Without novelty_cols, novelty runs on every feature column.
    built = SCENARIOS["condition_repeat_groups"]()
    built.objects["readout"] = built.objects["feature_a"] * 3 + 40
    novelty = SupportNoveltyEstimator(1.0, 1, None, 5, 1)
    rule = ScalarPrecisionStrategy("readout", 0.05, "fov", "upper_95")
    common = {
        "objective": POPULATION,
        "orders": PERMUTED,
        "novelty": novelty,
        "novelty_target": 0.2,
    }
    split = sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=["readout", *FEATURE_COLS],
        novelty_cols=list(FEATURE_COLS),
        strategies=[rule],
        **common,
    )
    novelty_only = sufficiency_report(
        built.objects, built.fovs, feature_cols=list(FEATURE_COLS), strategies=[], **common
    )
    rule_only = sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=["readout"],
        strategies=[rule],
        objective=POPULATION,
        orders=PERMUTED,
    )
    pd.testing.assert_frame_equal(split.next_fov, novelty_only.next_fov)
    pd.testing.assert_frame_equal(
        split.stops[split.stops["strategy"] == rule.name].reset_index(drop=True),
        rule_only.stops.reset_index(drop=True),
    )
    assert set(split.stops["strategy"]) == {rule.name, *novelty_only.stops["strategy"]}
    # The same rows, order and dtypes as one run over the same rules would give.
    combined = sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[ScalarPrecisionStrategy("feature_a", 0.05, "fov", "upper_95")],
        **common,
    )
    for table, name in (("final", "strategy"), ("stops", "strategy"), ("enough", "criterion")):
        mine, reference = getattr(split, table), getattr(combined, table)
        assert list(mine[name]) == list(reference[name]), table
        assert list(mine["condition"]) == list(reference["condition"]), table
        assert mine.dtypes.to_dict() == reference.dtypes.to_dict(), table
    assert "(feature_a and feature_b)" in split.summary(detail="full")
    with pytest.raises(ValueError, match="novelty_cols"):
        sufficiency_report(
            built.objects,
            built.fovs,
            feature_cols=["readout"],
            novelty_cols=["feature_a"],
            strategies=[rule],
            **common,
        )


def test_e9_new_fovs_are_worded_by_the_support_that_makes_them_new():
    one = SupportNoveltyEstimator(1.0, 1, None, 3, 1)
    two = SupportNoveltyEstimator(1.0, 2, None, 3, 1)
    assert "with no other FOV within distance 1" in novelty_definition(one)
    assert "fewer than 1 other" not in novelty_definition(one)
    assert "with fewer than 2 other FOVs within distance 1" in novelty_definition(two)
    row = {
        "chance_new": 0.1,
        "uninformative": None,
        "chance_new_at_most": 0.3,
        "confidence": 0.95,
        "fovs_with_new": 3,
        "fovs_imaged": 30,
        "unseen_state_max_frequency": 0.1,
    }
    assert "3 of 30 FOVs showed a state that no other FOV shows." in _next_fov_answer(
        row, None, None, 1
    )
    assert "3 of 30 FOVs showed a state that fewer than 2 other FOVs show." in (
        _next_fov_answer(row, None, None, 2)
    )


def _row(**extra):
    row = {
        "chance_new": 0.02,
        "uninformative": None,
        "chance_new_at_most": 0.12,
        "confidence": 0.95,
        "fovs_with_new": 0,
        "fovs_imaged": 24,
        "unseen_state_max_frequency": upper_bound(0, 24, 0.95),
        "fovs_without_observations": 0,
        "extra_fovs_if_nothing_new": 34,
        "extra_fovs_at_current_rate": 40,
        "extra_fovs_to_rule_out_target": 34,
        "min_novel_observations": 3,
    }
    return pd.Series({**row, **extra})


def test_p6_6_states_below_m_objects_per_field_are_said_never_to_count():
    text = _next_fov_answer(_row(), None, None)
    assert (
        "A state carried by fewer than 3 similar observations per FOV is never counted, "
        "however many FOVs hold it." in text
    )
    assert "never counted" not in _next_fov_answer(_row(min_novel_observations=1), None, None)


def test_p3_4_p4_9_the_next_field_answer_names_its_assumptions():
    calibrated = {"predicted": 0.04, "actual": 0.05, "bound_held": 0.95, "fovs_imaged": 10}
    text = _next_fov_answer(_row(), 0.05, {**calibrated, "draws": 20})
    assert "it treats FOVs as independent, representative draws" in text
    assert "neighbouring fields acquired in a raster" in text
    assert "The bound holds at a number of FOVs fixed in advance, not at the first FOV" in text
    assert "this check cannot reveal neighbour correlation" in text


def test_e8_fields_without_observations_are_counted_when_novelty_is_not_estimable():
    objects, fovs = _novel_acquisition()
    objects.loc[0, "a"] = np.nan
    report = sufficiency_report(
        objects,
        fovs,
        feature_cols=["a", "b"],
        strategies=[],
        objective=POPULATION,
        orders=PERMUTED,
        novelty=SupportNoveltyEstimator(0.5, 1, None, 2, 3),
    )
    row = report.next_fov.iloc[0]
    assert pd.isna(row["chance_new"])
    assert row["fovs_without_observations"] == 1


def test_the_unseen_state_bound_names_the_fovs_without_observations():
    # 3 fields with cells and 10 empty ones: the "about 3 / 13" count is right
    # for representative draws, but the reader must see that 10 could not
    # have shown anything.
    built = SCENARIOS["homogeneous"]()
    fovs = built.fovs.iloc[:13].copy()
    objects = built.objects[built.objects["image_file"].isin(fovs["image_file"].iloc[:3])]
    report = sufficiency_report(
        objects,
        fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
        novelty=SupportNoveltyEstimator(np.sqrt(2), 1, Standardize(), 2, 3),
    )
    assert report.next_fov["fovs_without_observations"].iloc[0] == 10
    answer = report.next_fov["answer"].iloc[0]
    assert "about 3 / 13" in answer
    assert "The count includes 10 FOVs without observations, which cannot show a state." in answer
    full = " ".join(report.summary(detail="full").split())  # both forms wrap their lines
    assert "about 3 / 13" in full and "13 fields (10 fields without observations)" in full
    short = " ".join(report.summary().split())
    assert "include fields without observations, which cannot show a state" in short


def test_a_state_seen_in_two_neighbouring_fovs_is_reported_as_seen_in_few():
    # rare_clustered: 10 rare cells in each of two adjacent FOVs of 40. With one
    # supporting FOV they cover each other, so the next-FOV chance is 0 and the
    # state went unmentioned; few_fovs=3 names the two fields.
    built = SCENARIOS["rare_clustered"]()
    novelty = SupportNoveltyEstimator(np.sqrt(2), 1, Standardize(), 2, 3)
    report = sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
        novelty=novelty,
        few_fovs=3,
    )
    row = report.next_fov.iloc[0]
    assert row["fovs_with_new"] == 0 and row["fovs_with_state_in_few"] == 2
    assert (
        "Seen in few FOVs: 2 of 40 FOVs hold a state that other FOVs show too, but fewer "
        "than 3 of them" in row["answer"]
    )
    full = " ".join(report.summary(detail="full").split())  # both forms wrap their lines
    assert "Seen in few fields: 2 of 40 fields hold a state seen in 2 to 3 fields" in full
    short = " ".join(report.summary().split())
    assert "look at those fields before calling the sample settled" in short
    with pytest.raises(ValueError, match="few_fovs must exceed"):
        sufficiency_report(
            built.objects,
            built.fovs,
            feature_cols=list(FEATURE_COLS),
            strategies=[],
            objective=POPULATION,
            orders=[AcquisitionOrder.permuted(0)],
            novelty=novelty,
            few_fovs=1,
        )


def test_a_state_seen_in_few_fovs_gets_a_planning_line_from_its_incidence():

    built = SCENARIOS["rare_clustered"]()
    novelty = SupportNoveltyEstimator(np.sqrt(2), 1, Standardize(), 2, 3)
    report = sufficiency_report(
        built.objects,
        built.fovs,
        feature_cols=list(FEATURE_COLS),
        strategies=[],
        objective=POPULATION,
        orders=[AcquisitionOrder.permuted(0)],
        novelty=novelty,
        few_fovs=3,
    )
    row = report.next_fov.iloc[0]
    assert row["few_state_incidence"] == pytest.approx(2 / 40)
    assert 0 < row["few_state_incidence_low"] < 0.05 < row["few_state_incidence_high"] < 0.2
    assert row["fovs_to_see_again"] == fovs_to_detect(0.05, 0.95, 1) == 59
    assert row["fovs_to_see_again_low_end"] == fovs_to_detect(
        row["few_state_incidence_low"], 0.95, 1
    )
    answer = row["answer"]
    assert "Planning for such a state: these FOVs together are 5% of FOVs (95% interval" in answer
    assert "image about 59 independent representative FOVs, up to" in answer
    assert "Fields that cluster the state need more." in answer
    full = " ".join(report.summary(detail="full").split())  # both forms wrap their lines
    assert "together 5% of fields (95% interval" in full
    assert "about 59 independent representative fields, up to" in full
    assert "Fields that cluster a state need more fields than the planning numbers." in full
    short = " ".join(report.summary().split())
    # The recurrence projection is in the full form; the short form keeps the actionable line.
    assert "takes about 59 independent representative fields" not in short
    assert "look at those fields before calling the sample settled" in short


def test_short_novelty_lines_with_pooled_technical_repeats():
    frame = pd.DataFrame(
        {
            "chance_new": [0.1, 0.2],
            "reason": [None, None],
            "uninformative": [None, None],
            "confidence": [0.95, 0.95],
            "chance_new_at_most": [0.3, 0.4],
            "fovs_with_new": [0, 0],
            "unseen_state_max_frequency": [0.2, 0.25],
            "unseen_state_max_technical_share": [0.5, np.nan],
            "min_novel_observations": [1, 1],
            "fovs_without_observations": [0, 0],
            "condition": ["A", "B"],
        }
    )
    report = SimpleNamespace(
        next_fov=frame,
        group_cols=("condition",),
        observation_unit="cell",
        observation_unit_declared=True,
    )
    lines, cautions = _novelty_lines(report, None)
    assert lines == [
        (
            "One more field: no field showed a state counted as new, in both groups; nominal 95% "
            "bound for the next field 30 to 40%."
        ),
        (
            "Not yet seen: a state no field has shown is in at most 20 to 25% of fields (95% "
            "confidence); rarer states can remain."
        ),
        (
            "Pooled technical repeats (1 of 2 groups): a state none of them showed is in at most "
            "50% of technical repeats (95% confidence)."
        ),
    ]
    assert cautions == [
        (
            "the next-field bound is approximate: the leave-one-field-out outcomes share their "
            "reference fields"
        ),
        (
            "the novelty bounds treat fields as independent, representative draws: neighbouring "
            "fields acquired in a raster over patchy states make them too low"
        ),
        (
            "fields of one technical repeat are not independent of each other: where a group pools "
            "technical repeats, the field bound is optimistic"
        ),
    ]
    assert [is_assumption(c) for c in cautions] == [True, True, False]


def test_next_fov_answer_when_states_in_few_fields_are_not_estimable():
    row = {
        "chance_new": 0.1,
        "reason": None,
        "uninformative": None,
        "confidence": 0.95,
        "chance_new_at_most": 0.3,
        "fovs_with_new": 1,
        "fovs_imaged": 10,
        "fovs_without_observations": 0,
        "min_novel_observations": 1,
        "unseen_state_max_frequency": 0.26,
        "few_fovs": 3,
        "fovs_with_state_in_few": np.nan,
        "few_reason": "too few fields",
        "technical_repeats": None,
    }
    assert _next_fov_answer(row, None, None) == (
        "Chance: 10% (nominal 95% upper bound 30%, approximate: the leave-one-FOV-out outcomes "
        "share their reference FOVs, and it treats FOVs as independent, representative draws, "
        "so neighbouring fields acquired in a raster over patchy states make it too low); 1 of "
        "10 FOVs showed a state that no other FOV shows.\nNot yet seen: a state this definition "
        "detects but no FOV has shown is in at most 26% of FOVs (95% confidence, about 3 / 10), "
        "if FOVs are independent, representative draws. Rarer states can remain.\nSeen in few "
        "FOVs: not estimable (too few fields)."
    )
