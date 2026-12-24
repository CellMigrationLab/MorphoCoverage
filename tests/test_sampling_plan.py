"""The frozen plan of a live session (#83): saved and read back exactly, never changed by a later
default, and run by ``live_session`` as it was written."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from dataclasses import replace

import pytest
from _helpers_workflows import READOUT, _acquisition, _rare
from _helpers_workflows import _setup as _any_setup
from contract_registry import STRATEGIES_UNDER_CONTRACT

from morphocoverage import ObjectiveConfig, RareTarget
from morphocoverage.policies import ThresholdPolicy
from morphocoverage.strategies import FixedFOVStrategy, SamplingStrategy, ScalarPrecisionStrategy
from morphocoverage.transforms import PCA, Chain, RobustStandardize
from morphocoverage.workflows import (
    LiveTables,
    SamplingPlan,
    Setup,
    live_session,
    optimise,
    sampling_plan,
)
from morphocoverage.workflows.sampling_plan import PlanVersionWarning
from morphocoverage.workflows.setup import default_novelty

# The package exports the function under the module's name.
plan_module = sys.modules["morphocoverage.workflows.sampling_plan"]
COLUMNS = {"fov_col": "image_file", "group_cols": ("condition", "biological_repeat")}


def _setup(**changes) -> Setup:
    return _any_setup(**{**COLUMNS, **changes})


def _changed(text: str, sealed: bool = False, **change) -> str:
    """The plan's file with some keys changed; ``sealed``: with a checksum that fits."""
    record = {**json.loads(text), **change}
    if sealed:
        kept = {k: v for k, v in record.items() if k != "checksum"}
        words = json.dumps(kept, indent=2, sort_keys=True, ensure_ascii=False)
        record["checksum"] = hashlib.sha256(words.encode()).hexdigest()
    return json.dumps(record)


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
    given = {"chosen": "2025 pilot", "evidence": ["Right in 6 of 6 wells of another experiment."]}
    plan = sampling_plan(_setup(rare=_rare()), objective=objective, **given)
    path = plan.save(tmp_path / "plan.json")
    read = SamplingPlan.load(path)
    assert read == plan and isinstance(read.objective.rare, RareTarget)
    said = " ".join(read.summary().split())
    assert "Status: declared by you: Right in 6 of 6 wells" in said
    assert "nothing about whether a result would repeat in another biological repeat" in said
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


def test_a_file_with_any_value_changed_is_refused():
    text = sampling_plan(_setup()).to_json()
    record = json.loads(text)
    setup = record["setup"]
    changes = [
        {"rules": record["rules"][:1]},
        {"rules": [{**record["rules"][0], "settings": {}}, *record["rules"][1:]]},
        {"objective": {"objective": "distribution", "rare": None}},
        {"chosen": "another reason"},
        {"made_with": "MorphoCoverage 9"},
        {"checksum": "0" * 64},
        *({"setup": {**setup, name: None}} for name in setup if setup[name] is not None),
        {"setup": {**setup, "observation_unit": "cell"}},
    ]
    for change in changes:
        with pytest.raises(ValueError, match="a value in the file was changed"):
            SamplingPlan.from_json(_changed(text, **change))
    del record["checksum"]
    with pytest.raises(ValueError, match="a value in the file was changed"):
        SamplingPlan.from_json(json.dumps(record))
    # The same values written otherwise (another layout) are the same plan.
    assert SamplingPlan.from_json(_changed(text)).to_json() == text


def test_a_foreign_file_is_refused():
    text = sampling_plan(_setup()).to_json()
    mine = [{"type": "Mine", "settings": {}, "config_id": "x"}]
    other = [{**json.loads(text)["rules"][0], "config_id": "x"}]
    for change, says in (
        ({"rules": mine}, "no packaged rule"),
        ({"rules": other}, "is not the one that was saved"),
        ({"morphocoverage_sampling_plan": 9}, "format 9"),
        ({"status": "validated"}, "status must be one of"),
    ):
        with pytest.raises(ValueError, match=says):
            SamplingPlan.from_json(_changed(text, sealed=True, **change))
    for text in ("not json", "[]", "{}"):
        with pytest.raises(ValueError, match="not a sampling plan"):
            SamplingPlan.from_json(text)


def test_a_plan_of_other_code_is_read_with_a_warning(monkeypatch):
    """Another version, or a development copy, whose code changes under one number."""

    def read(made: str, here: str) -> None:
        monkeypatch.setattr(plan_module, "version_text", lambda: made)
        text = sampling_plan(_setup()).to_json()
        monkeypatch.setattr(plan_module, "version_text", lambda: here)
        SamplingPlan.from_json(text)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read("MorphoCoverage 1.0", "MorphoCoverage 1.0")
    for made, here, says in (
        ("MorphoCoverage 1.0", "MorphoCoverage 1.1", "made with MorphoCoverage 1.0, and this is"),
        *[("MorphoCoverage 1.0 (development copy)",) * 2 + ("made with a development copy",)],
    ):
        with pytest.warns(PlanVersionWarning, match=says):
            read(made, here)


def test_another_column_in_the_tables_does_not_change_the_groups_of_a_plan():
    objects, fovs = _acquisition()
    plan = SamplingPlan.from_json(sampling_plan(_setup()).to_json())
    wells = {name: f"W{i % 2}" for i, name in enumerate(fovs["image_file"].unique())}
    objects, more = (t.assign(technical_repeat=t["image_file"].map(wells)) for t in (objects, fovs))
    updates = LiveTables(live_session(plan)).update(objects, more)
    assert {tuple(r.group) for u in updates for r in u.results} == {COLUMNS["group_cols"]}


@pytest.mark.parametrize("name", ["fov_col", "group_cols"])
def test_a_plan_needs_its_columns_named(name):
    with pytest.raises(ValueError, match=f"the Setup has no {name}"):
        sampling_plan(replace(_setup(), **{name: None}))


def test_a_rule_on_several_transforms_is_saved():
    features = list(_setup().features)
    chain = Chain([RobustStandardize(), PCA(2)])
    rule = replace(_setup(novelty=default_novelty(features)).novelty_rule(), transform=chain)
    read = SamplingPlan.from_json(sampling_plan(_setup(), [rule]).to_json()).rules[0]
    assert read == rule and read.config_id == rule.config_id


def test_what_cannot_be_frozen_or_supported_is_refused():
    with pytest.raises(ValueError, match="empty sentence"):
        sampling_plan(_setup(), evidence=[""])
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
    # The Setup names no column: the plan holds those of the tables.
    found = optimise(
        objects, fovs, _any_setup(), reservoir_fraction=0.5, dispersed_orders=1, **more
    )
    plan = found.sampling_plan(chosen="the published rule")
    assert {name: getattr(plan.setup, name) for name in COLUMNS} == COLUMNS
    assert plan.status == "replayed" and len(plan.rules) == len(_setup().stopping_rules())
    said = " ".join(plan.summary().split())
    assert "Status: replayed on this experiment, on fields held back:" in said
    assert "50% of the fields held back" in said and "Chosen: the published rule" in said
    assert all("said stop before the held-back fields" in line for line in plan.evidence[1:])
    assert SamplingPlan.from_json(plan.to_json()) == plan
    with pytest.raises(ValueError, match="did not replay"):
        found.sampling_plan([FixedFOVStrategy(7)])
