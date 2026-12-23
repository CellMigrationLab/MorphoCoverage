"""The frozen plan of a live session (#83): saved and read back exactly, never changed by a later
default, and run by ``live_session`` as it was written."""

from __future__ import annotations

import json

import pytest
from _helpers_workflows import READOUT, _acquisition, _rare, _setup
from contract_registry import STRATEGIES_UNDER_CONTRACT

from morphocoverage import ObjectiveConfig, RareTarget
from morphocoverage.policies import ThresholdPolicy
from morphocoverage.strategies import FixedFOVStrategy, SamplingStrategy, ScalarPrecisionStrategy
from morphocoverage.workflows import (
    LiveTables,
    SamplingPlan,
    Setup,
    live_session,
    optimise,
    sampling_plan,
)


def _strategy(entry: object) -> SamplingStrategy:
    return entry if isinstance(entry, SamplingStrategy) else entry()


@pytest.mark.parametrize("entry", STRATEGIES_UNDER_CONTRACT)
def test_every_packaged_rule_comes_back_as_it_was_saved(entry):
    rule = _strategy(entry)
    plan = sampling_plan(_setup(), [rule])
    read = SamplingPlan.from_json(plan.to_json())
    assert read.rules[0].config_id == rule.config_id and type(read.rules[0]) is type(rule)
    assert read.rules[0].parameters == rule.parameters
    assert read.to_json() == plan.to_json()


def test_a_plan_is_saved_once_and_read_back_equal(tmp_path):
    objective = ObjectiveConfig("balanced", rare=_rare())
    given = {"status": "held_out_samples", "chosen": "2025 pilot", "evidence": ["6 of 6 wells."]}
    plan = sampling_plan(_setup(rare=_rare()), objective=objective, **given)
    path = plan.save(tmp_path / "plan.json")
    read = SamplingPlan.load(path)
    assert read == plan and isinstance(read.objective.rare, RareTarget)
    with pytest.raises(FileExistsError):
        plan.save(path)


def test_the_plan_keeps_its_rule_when_the_setup_or_a_default_changes(monkeypatch):
    text = sampling_plan(_setup()).to_json()
    before = [rule.config_id for rule in _setup().stopping_rules()]
    monkeypatch.setattr(Setup, "stopping_rules", lambda self: self.rules or (FixedFOVStrategy(2),))
    assert [r.config_id for r in live_session(_setup()).strategies] != before
    session = live_session(SamplingPlan.from_json(text))
    assert [r.config_id for r in session.strategies] == before


def test_the_live_session_decides_the_same_from_the_file_as_from_the_setup():
    objects, fovs = _acquisition()
    setup = _setup()
    plan = SamplingPlan.from_json(sampling_plan(setup).to_json())
    here = LiveTables(live_session(setup)).update(objects, fovs)
    there = LiveTables(live_session(plan)).update(objects, fovs)
    assert len(here) == len(there) == len(fovs)
    for mine, frozen in zip(here, there, strict=True):
        for one, other in zip(mine.results, frozen.results, strict=True):
            assert (one.config_id, one.decision) == (other.config_id, other.decision)
            assert one.evidence == other.evidence


def test_a_plan_names_its_features_and_takes_no_rule_beside_it():
    plan = sampling_plan(_setup())
    assert json.loads(plan.to_json())["setup"]["features"] == list(_setup().features)
    with pytest.raises(TypeError, match="frozen"):
        live_session(plan, (FixedFOVStrategy(3),))
    with pytest.raises(TypeError, match="Setup or a SamplingPlan"):
        live_session(plan.to_json())


def test_an_edited_or_foreign_file_is_refused():
    record = json.loads(sampling_plan(_setup()).to_json())
    record["rules"][0]["settings"]["target_cv"] = 0.5
    with pytest.raises(ValueError, match="is not the one that was saved"):
        SamplingPlan.from_json(json.dumps(record))
    for change, says in (
        ({"rules": [{"type": "Mine", "settings": {}, "config_id": "x"}]}, "no packaged rule"),
        ({"morphocoverage_sampling_plan": 9}, "format 9"),
        ({"more": 1}, "one too many"),
        ({"status": "validated"}, "status must be one of"),
    ):
        edited = {**json.loads(sampling_plan(_setup()).to_json()), **change}
        with pytest.raises(ValueError, match=says):
            SamplingPlan.from_json(json.dumps(edited))
    for text in ("not json", "[]", "{}"):
        with pytest.raises(ValueError, match="not a sampling plan"):
            SamplingPlan.from_json(text)


def test_what_cannot_be_frozen_or_supported_is_refused():
    with pytest.raises(ValueError, match="needs evidence"):
        sampling_plan(_setup(), status="held_out_datasets")
    own = SamplingStrategy(
        ScalarPrecisionStrategy(READOUT, 0.05, "fov", "point").estimators,
        [ThresholdPolicy("averaging_cv", 0.05)],
        name="mine",
    )
    with pytest.raises(TypeError, match="only the packaged rules"):
        sampling_plan(_setup(), [own])


def test_optimise_gives_the_plan_with_what_its_replay_found():
    objects, fovs = _acquisition()
    more = {"fov_counts": [2, 4], "n_splits": 2, "draws": 5, "permuted_orders": 2}
    found = optimise(objects, fovs, _setup(), reservoir_fraction=0.5, dispersed_orders=1, **more)
    plan = found.sampling_plan(chosen="the published rule")
    assert plan.status == "calibrated" and len(plan.rules) == len(_setup().stopping_rules())
    said = " ".join(plan.summary().split())
    assert "50% of the fields held back" in said and "Chosen: the published rule" in said
    assert all("said stop before the held-back fields" in line for line in plan.evidence[1:])
    assert SamplingPlan.from_json(plan.to_json()) == plan
    with pytest.raises(ValueError, match="did not replay"):
        found.sampling_plan([FixedFOVStrategy(7)])
