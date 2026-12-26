"""The fields a live session waits for before any rule says "enough" (``Setup.min_fovs``)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from morphocoverage.settings import _min_fovs, load_settings
from morphocoverage.strategies import FixedFOVStrategy, FixedObjectStrategy, ScalarPrecisionStrategy
from morphocoverage.workflows import (
    LiveFolder,
    LiveTables,
    SamplingPlan,
    Setup,
    live_session,
    sampling_plan,
    write_fov,
)

# Without an upper bound this rule judges its limit from 2 fields on: these fields are alike.
EARLY = ScalarPrecisionStrategy("area", 0.5, resampling_unit="fov", sd_estimate="point")
COLUMNS = {"fov_col": "position_id", "group_cols": ("condition", "biological_repeat")}
FIELDS = 7


def _field(number, well="A1"):
    area = np.random.default_rng(number).normal(100, 10, 20)
    place = {"condition": "drug", "biological_repeat": "R1", "technical_repeat": well}
    return pd.DataFrame({"area": area}), {**place, "position_id": f"p{number}"}


@pytest.fixture
def folder(tmp_path):
    for number in range(1, FIELDS + 1):
        write_fov(tmp_path, *_field(number))
    return tmp_path


def _setup(rule=EARLY, **changes):
    return Setup(readout="area", observation_unit="cell", rules=(rule,), **changes)


def _first(updates):
    """The first field at which the deciding rule says enough (``None``: at none)."""
    said = [n for n, u in enumerate(updates, 1) if u.results[0].rule_decision.value == "stop"]
    return said[0] if said else None


def _said(update, detail="short"):
    return " ".join(update.summary(detail).split())


@pytest.mark.parametrize(
    ("given", "first"),
    [({}, 5), ({"min_fovs": 1}, 2), ({"min_fovs": 3}, 3), ({"min_fovs": 20}, None)],
)
def test_no_rule_says_enough_before_the_minimum(folder, given, first):
    setup = _setup(watched_rules=(FixedObjectStrategy(20),), **given)
    updates = LiveFolder(folder, live_session(setup)).poll()
    assert _first(updates) == first
    least = given.get("min_fovs", 5)
    watched = [u.watched[0].rule_decision.value for u in updates]
    assert watched == ["stop" if n >= least else "continue" for n in range(1, FIELDS + 1)]
    lines = pd.read_csv(folder / "decisions.csv")
    assert set(lines["min_fovs"]) == {least}
    early = lines["field_in_group"] < least
    assert set(lines.loc[early, "says"]) <= {"not yet", "undefined"}


def test_the_text_says_which_minimum_and_whose(folder):
    updates = LiveFolder(folder, live_session(_setup())).poll()
    for detail in ("short", "full"):
        assert 'no rule says "enough" before 5 fields (the default)' in _said(updates[2], detail)
        assert 'no rule could say "enough" before 5 fields (the default)' in _said(
            updates[4], detail
        )
    assert "2 more fields" in _said(updates[2]) and "≥5 fields" in _said(updates[2])
    (folder / "decisions.csv").unlink()
    updates = LiveFolder(folder, live_session(_setup(min_fovs=3))).poll()
    assert "before 3 fields (your setting; the default is 5)" in _said(updates[1])


def test_the_users_own_number_of_fields_applies_and_is_said(folder):
    updates = LiveFolder(folder, live_session(_setup(FixedFOVStrategy(3)))).poll()
    assert _first(updates) == 3
    own = "your own number of fields, 3, applies here, not the minimum of 5 fields (the default)"
    for detail in ("short", "full"):
        said = _said(updates[2], detail)
        assert own in said and "no rule could say" not in said
    above = LiveFolder(folder, live_session(_setup(FixedFOVStrategy(6), min_fovs=2))).poll()
    assert _first(above) == 6 and "your own number" not in _said(above[5])


def test_the_whole_repeat_waits_too(tmp_path):
    for number, well in enumerate(("A1", "A2", "A1", "A2", "A1"), 1):
        write_fov(tmp_path, *_field(number, well))
    updates = LiveFolder(tmp_path, live_session(_setup())).poll()
    whole = [u._repeats.results[0].rule_decision.value for u in updates]
    assert whole[1:] == ["continue", "continue", "continue", "stop"]


def test_changing_the_minimum_after_the_start_is_marked(folder):
    LiveFolder(folder, live_session(_setup())).poll()
    update = LiveFolder(folder, live_session(_setup(min_fovs=3))).poll()[-1]
    assert update.rule_changes == (FIELDS,)
    assert "their minimum number of fields, were changed after 7 fields" in _said(update)
    lines = pd.read_csv(folder / "decisions.csv")
    assert dict(lines.groupby("rule_set")["min_fovs"].first()) == {1: 5, 2: 3}
    assert SamplingPlan.load(folder / "sampling_plan_2.json").setup.min_fovs == 3
    # The same minimum again: nothing new is recorded.
    assert LiveFolder(folder, live_session(_setup(min_fovs=3))).poll()[-1].rule_changes == (FIELDS,)
    assert len(pd.read_csv(folder / "decisions.csv")) == len(lines)


def test_every_route_gives_the_same_minimum(folder):
    """A settings file, Python, a saved plan and tables in memory."""
    file = folder / "settings.toml"
    file.write_text("[stopping]\nmin_fovs = 3\n")
    setup = _setup(min_fovs=_min_fovs(load_settings(file)))
    assert setup == _setup(min_fovs=3) == replace(_setup(), min_fovs=3)
    plan = sampling_plan(replace(setup, **COLUMNS))
    assert 'No rule says "enough" before 3 fields (your setting' in plan.summary()
    again = SamplingPlan.from_json(plan.to_json())
    assert again.setup.min_fovs == 3
    assert _first(LiveFolder(folder, live_session(again)).poll()) == 3
    parts = [_field(number) for number in range(1, FIELDS + 1)]
    fovs = pd.DataFrame([place for _, place in parts])
    objects = pd.concat([table.assign(**place) for table, place in parts], ignore_index=True)
    tables = LiveTables(live_session(replace(setup, **COLUMNS)))
    assert _first(tables.update(objects, fovs)) == 3
