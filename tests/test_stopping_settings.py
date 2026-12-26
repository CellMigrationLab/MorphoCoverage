"""The ``[stopping]`` settings: the rules that decide and the rules only shown."""

from __future__ import annotations

import inspect

import pytest

from morphocoverage import strategies
from morphocoverage._stopping_settings import MIN_FOVS, min_fovs_words
from morphocoverage.results import _counts_observations
from morphocoverage.settings import (
    SettingsError,
    _min_fovs,
    _planned_repeats,
    load_settings,
    stopping_rules,
)
from morphocoverage.strategies.base import SamplingStrategy
from morphocoverage.workflows import Setup

PER_FIELD = {
    "rule": "ScalarPrecisionStrategy",
    "target_cv": 0.05,
    "resampling_unit": "fov",
    "sd_estimate": "upper_95",
}
PER_CELL = {**PER_FIELD, "resampling_unit": "object"}
SPREAD = {
    "rule": "DescriptorSpreadStrategy",
    "tolerance": 1.0,
    "n_resamples": 100,
    "random_state": 0,
}


def _counts_cells(rule: SamplingStrategy) -> bool:
    return _counts_observations(rule.configuration)


def _rules(**stopping: object):
    return stopping_rules({"stopping": stopping}, "area")


def test_the_default_pair_written_out_is_the_default():
    decide, watched = _rules(rules=[PER_CELL, PER_FIELD])
    assert [r.config_id for r in decide] == [
        r.config_id for r in Setup(readout="area").stopping_rules()
    ]
    assert watched == ()


def test_without_rules_the_default_decides():
    assert _rules() == (None, ())
    assert _rules(watched=[PER_CELL])[0] is None


@pytest.mark.parametrize(
    "entry",
    [
        {"rule": "FixedObjectStrategy", "target_objects": 100},
        {"rule": "FixedObservationStrategy", "target_observations": 100},
        PER_CELL,
        {**SPREAD, "resampling_unit": "object"},
    ],
)
def test_a_rule_that_counts_cells_is_only_shown(entry):
    with pytest.raises(SettingsError, match="samples fields. Put it under watched"):
        _rules(rules=[entry])
    # Beside a rule on fields with other limits, it would still not be the default pair.
    with pytest.raises(SettingsError, match="counts cells"):
        _rules(rules=[entry, {**PER_FIELD, "target_cv": 0.1}])
    assert _counts_cells(_rules(watched=[entry])[1][0])


def test_which_rules_count_cells():
    """The four classes, and the two of them that only do so per cell, of the packaged rules."""
    kinds = [getattr(strategies, name) for name in strategies.__all__]
    rules = [k for k in kinds if isinstance(k, type) and issubclass(k, SamplingStrategy)]
    per_unit = {k.__name__ for k in rules if "resampling_unit" in inspect.signature(k).parameters}
    assert per_unit == {"ScalarPrecisionStrategy", "DescriptorSpreadStrategy"}
    assert len(rules) == 14  # the 13 rules and their base class: say of a new one if it counts
    assert not _counts_cells(_rules(rules=[{**SPREAD, "resampling_unit": "fov"}])[0][0])
    assert not _counts_cells(strategies.FixedAreaStrategy(1.0, "area_um2"))


@pytest.mark.parametrize(
    ("stopping", "said"),
    [
        ({"rules": []}, "is empty"),
        ({"rules": "FixedFOVStrategy"}, "must be a list of rules"),
        ({"rules": [{"rule": "Fixed"}]}, "'Fixed' is not a packaged rule"),
        ({"rules": [{"rule": ["FixedFOVStrategy"]}]}, "is not a packaged rule"),
        ({"rules": [{"rule": "FixedFOVStrategy"}]}, "also needs target_fovs"),
        ({"rules": [{"rule": "FixedFOVStrategy", "target_fovs": "8"}]}, "integer count"),
        ({"rules": [{"rule": "FixedFOVStrategy", "target": 8}]}, "no setting 'target'"),
        ({"rules": [PER_FIELD], "watched": [PER_FIELD]}, "twice"),
        ({"rules": [{**PER_FIELD, "target_cv": "5%"}]}, "a number, not '5%': write 0.05 for 5%"),
    ],
)
def test_what_cannot_be_used_is_refused_when_the_settings_are_read(stopping, said):
    with pytest.raises(SettingsError, match=said):
        load_settings({"stopping": stopping})


def test_a_rule_takes_the_readout_unless_it_names_its_feature():
    assert _rules(rules=[PER_FIELD])[0][0].feature == "area"
    assert _rules(rules=[{**PER_FIELD, "feature": "length"}])[0][0].feature == "length"
    settings = load_settings({"entry": {"readout": "speed"}, "stopping": {"rules": [PER_FIELD]}})
    assert stopping_rules(settings)[0][0].feature == "speed"
    with pytest.raises(SettingsError, match="give feature or a readout"):
        stopping_rules({"stopping": {"rules": [PER_FIELD]}})


def test_several_features_as_they_are():
    novelty = {
        "rule": "SupportNoveltyStrategy",
        "epsilon": 1.0,
        "tolerance": 0.05,
        "min_other_fovs": 1,
        "min_fovs": 3,
        "transform": "none",
    }
    assert _rules(rules=[novelty])[0][0].transform is None


def test_python_takes_every_rule():
    """A comparison of rules needs them all: the settings and a live session refuse."""
    rule = strategies.FixedObjectStrategy(100)
    assert Setup(readout="area", rules=(rule,)).stopping_rules() == (rule,)


def test_the_planned_repeats_are_read_and_checked():
    assert _planned_repeats(load_settings({"stopping": {"planned_repeats": 3}})) == 3
    assert _planned_repeats(load_settings({})) is None
    with pytest.raises(SettingsError, match=r"\[stopping\] planned_repeats must be"):
        load_settings({"stopping": {"planned_repeats": 0}})


@pytest.mark.parametrize("wrong", [0, -1, 2.5, True, "5"])
def test_the_minimum_fields_are_a_whole_number_from_1_on(wrong):
    with pytest.raises(SettingsError, match=r"\[stopping\] min_fovs must be"):
        load_settings({"stopping": {"min_fovs": wrong}})
    with pytest.raises(ValueError, match="a whole number from 1 on"):
        Setup(readout="area", min_fovs=wrong)


def test_the_minimum_fields_are_5_unless_set():
    assert Setup(readout="area").min_fovs == _min_fovs(load_settings({})) == MIN_FOVS == 5
    assert _min_fovs(load_settings({"stopping": {"min_fovs": 3}})) == 3
    assert min_fovs_words(5) == "5 fields (the default)"
    assert min_fovs_words(1) == "1 field (your setting; the default is 5)"
