"""Tests of ``workflows.plan_entry``: a plan from one file and its settings, the plan ``optimise``
gives on the same tables, never written over another."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from _helpers_entry import SETTINGS, certain_identity, feature_output
from _helpers_table import (
    FEATURES,
    OTHER_COLUMNS,
    TABLE_RUN,
    TABLE_SETTINGS,
    fiber_table,
    other_tool_table,
)
from morphobricks_preprocessing import EntryError

from morphocoverage import run_folder
from morphocoverage._acquisition_scope import PROVENANCE_COLUMNS
from morphocoverage._repeat_groups import PairingRefused
from morphocoverage.workflows import Setup, entry, optimise
from morphocoverage.workflows._entry_input import REBUILT_NOTE
from morphocoverage.workflows.plan_entry import FIELDS_JUDGED, PLAN_CHOICES, plan_folder
from morphocoverage.workflows.table_input import load_table

DESIGN = {"fov_counts": [1, 2], "reservoir_fraction": 0.5}


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    table = fiber_table(tmp_path_factory.mktemp("plan") / "run")
    return table, plan_folder(table, settings=TABLE_SETTINGS, **DESIGN)


def test_the_plan_is_the_one_optimise_gives_on_the_same_tables(planned):
    table, result = planned
    loaded = load_table(table, TABLE_SETTINGS)
    setup = Setup(
        readout="nematic_order",
        features=("nematic_order", "linearity_mean", "entropy_mean"),
        control={"condition": "ctrl"},
        observation_unit="cell",
        group_cols=result.plan.setup.group_cols,
    )
    same = optimise(loaded.objects, loaded.fovs, setup, **DESIGN)
    pd.testing.assert_frame_equal(
        result.plan.results["reliability"].curve.drop(columns=list(PROVENANCE_COLUMNS)),
        same.results["reliability"].curve,
    )
    assert result.plan.settings["fovs_from_observations"] is False


def test_the_saved_settings_and_choices_repeat_the_plan(planned, tmp_path):
    table, result = planned
    choices = json.loads((result.output / PLAN_CHOICES).read_text(encoding="utf-8"))
    assert choices == DESIGN
    again = plan_folder(
        table, tmp_path / "again", settings=result.output / "settings_used.toml", **choices
    )
    for name in (FIELDS_JUDGED, "plan_full.txt"):
        assert (again.output / name).read_bytes() == (result.output / name).read_bytes()


def test_the_folder_holds_the_plan_the_choices_and_the_settings(planned):
    table, result = planned
    assert result.output == table.parent.resolve() / "features__morphocoverage_plan"
    assert sorted(p.name for p in result.output.iterdir()) == [
        "fields_judged.csv",
        "morphocoverage_answers.json",
        "plan_choices.json",
        "plan_full.txt",
        "plan_short.txt",
        "scan.txt",
        "settings_used.toml",
    ]
    text = (result.output / "plan_short.txt").read_text(encoding="utf-8")
    assert text.startswith("The question: would 1 or 2 fields per group have been enough?")
    assert "coherency_mean" in text  # the feature without a value, dropped, is said
    assert result.plan.summary() in text
    judged = pd.read_csv(result.output / FIELDS_JUDGED)
    assert len(judged) == len(result.plan.results["reliability"].curve)
    before = {p.name: p.read_bytes() for p in result.output.iterdir()}
    with pytest.raises(FileExistsError, match="already there"):
        plan_folder(table, settings=TABLE_SETTINGS, **DESIGN)
    assert {p.name: p.read_bytes() for p in result.output.iterdir()} == before


def test_the_design_choices_are_asked_for_and_the_settings_refused_as_run_refuses(tmp_path):
    table = fiber_table(tmp_path)
    with pytest.raises(TypeError, match="fov_counts"):
        plan_folder(table, settings=TABLE_SETTINGS, reservoir_fraction=0.5)
    with pytest.raises(TypeError, match="reservoir_fraction"):
        plan_folder(table, settings=TABLE_SETTINGS, fov_counts=[2])
    with pytest.raises(EntryError, match="ENTRY_SETTING_MISSING"):
        plan_folder(table, settings={"entry": {"fovs": "fovs.csv"}}, **DESIGN)
    with pytest.raises(ValueError, match="reservoir_fraction"):
        plan_folder(table, settings=TABLE_SETTINGS, fov_counts=[2], reservoir_fraction=1.5)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["features.csv", "fovs.csv"]


def test_a_table_without_its_fields_and_a_feature_output_are_planned_too(tmp_path):
    run = {k: v for k, v in TABLE_RUN.items() if k != "control"}
    settings = {"entry": {**run, "features": FEATURES, "columns": OTHER_COLUMNS}}
    result = plan_folder(other_tool_table(tmp_path), settings=settings, **DESIGN)
    # The fields acquired empty are unknown: said before the plan, in it and in its table.
    assert REBUILT_NOTE in (result.output / "plan_short.txt").read_text(encoding="utf-8")
    assert "The FOV table was rebuilt from the observations" in result.plan.summary()
    assert result.plan.settings["fovs_from_observations"] is True
    judged = pd.read_csv(result.output / FIELDS_JUDGED)
    assert set(judged["acquisition_scope"]) == {"fields with observations"}
    assert result.plan.results["reliability"].curve["fovs_from_observations"].all()
    folder = feature_output(tmp_path)
    planned = plan_folder(folder, tmp_path / "mine", settings=SETTINGS, **DESIGN)
    assert planned.output == (tmp_path / "mine").resolve()
    assert (planned.output / FIELDS_JUDGED).exists()


def test_repeats_that_cannot_be_paired_are_refused_where_a_report_leaves_analyses_out(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(entry, "brick_identity", certain_identity)
    table = fiber_table(tmp_path)
    for path in (table, tmp_path / "fovs.csv"):
        pd.read_csv(path).drop(columns=["repeat_group", "condition_id"]).to_csv(path, index=False)
    settings = {"entry": {**TABLE_SETTINGS["entry"], "control": {"condition": "control"}}}
    report = run_folder(table, settings=settings).output
    assert "repeat_group_absent" in (report / "report_short.txt").read_text(encoding="utf-8")
    with pytest.raises(PairingRefused) as refused:
        plan_folder(table, settings=settings, **DESIGN)
    assert refused.value.code == "repeat_group_absent"
    assert not (tmp_path / "features__morphocoverage_plan").exists()
