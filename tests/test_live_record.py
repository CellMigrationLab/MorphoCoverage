"""What a live session shows and writes: watched rules, ``decisions.csv``, changed rules."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from morphocoverage import RareTarget
from morphocoverage.results import Decision
from morphocoverage.strategies import (
    DescriptorPlateauStrategy,
    FixedAreaStrategy,
    FixedFOVStrategy,
    FixedObjectStrategy,
    FixedObservationStrategy,
    FOVBootstrapStrategy,
    FOVIncidencePlanStrategy,
    RareIncidenceStrategy,
    ScalarPrecisionStrategy,
)
from morphocoverage.workflows import (
    LiveFolder,
    LiveTables,
    SamplingPlan,
    Setup,
    live_session,
    sampling_plan,
    write_fov,
)

COLUMNS = {"fov_col": "position_id", "group_cols": ("condition", "biological_repeat")}


def _write(folder, first, last, repeat="R1", cells=20):
    for number in range(first, last + 1):
        rng = np.random.default_rng(number)
        write_fov(
            folder,
            pd.DataFrame({"area": rng.normal(100, 10, cells)}),
            {"condition": "drug", "biological_repeat": repeat, "position_id": f"p{number}"},
        )


def _live(folder, *rules, watched=(), **setup):
    declared = Setup(
        readout="area",
        observation_unit="cell",
        rules=rules or None,
        watched_rules=watched,
        **setup,
    )
    return LiveFolder(folder, live_session(declared))


def _lines(folder):
    return pd.read_csv(folder / "decisions.csv")


def test_a_watched_rule_is_shown_and_never_decides(tmp_path):
    _write(tmp_path, 1, 4)
    alone = _live(tmp_path / ".", FixedFOVStrategy(4)).poll()
    (tmp_path / "decisions.csv").unlink()
    (tmp_path / "sampling_plan.json").unlink()
    watched = (FixedFOVStrategy(2), FixedFOVStrategy(9))
    beside = _live(tmp_path, FixedFOVStrategy(4), watched=watched)
    updates = beside.watch(until_stop=True, timeout=0, on_update=None)
    assert [[r.decision for r in u.results] for u in updates] == [
        [r.decision for r in u.results] for u in alone
    ]
    assert [r.rule_decision for r in updates[2].watched] == [Decision.STOP, Decision.CONTINUE]
    shown = updates[2].summary()
    assert "continue: the rule does not yet say enough" in shown
    assert "Only shown, these never decide:" in shown.split("fixed 2 fields")[0]
    assert "Only shown, these never decide:" in updates[2].summary("full")


def test_a_rule_that_decides_cannot_also_be_watched():
    with pytest.raises(ValueError, match="already decides"):
        live_session(
            Setup(
                readout="area", rules=(FixedFOVStrategy(4),), watched_rules=(FixedFOVStrategy(4),)
            )
        )


def test_every_answer_is_written_once(tmp_path):
    _write(tmp_path, 1, 3)
    watched = (FixedObjectStrategy(30),)
    _live(tmp_path, FixedFOVStrategy(3), watched=watched, min_fovs=1).poll()
    first = (tmp_path / "decisions.csv").read_bytes()
    _live(tmp_path, FixedFOVStrategy(3), watched=watched, min_fovs=1).poll()
    assert (tmp_path / "decisions.csv").read_bytes() == first
    lines = _lines(tmp_path)
    decides = lines[lines["role"] == "decides"]
    assert list(decides["answer"]) == ["continue", "continue", "enough"]
    assert list(decides["position"]) == ["p1", "p2", "p3"]
    assert set(decides["group"]) == {"condition=drug; biological_repeat=R1"}
    watched = lines[lines["role"] == "watched"]
    assert list(watched["value"]) == [20, 40, 60] and set(watched["limit"]) == {30}
    assert list(watched["says"]) == ["not yet", "enough", "enough"]
    assert set(lines["chosen_after"]) == {0}


def test_a_changed_rule_is_recorded_and_said_at_every_stop(tmp_path):
    _write(tmp_path, 1, 3)
    assert "were changed" not in _live(tmp_path, FixedFOVStrategy(3)).poll()[-1].summary()
    changed = _live(tmp_path, FixedFOVStrategy(2))
    updates = changed.poll()
    _write(tmp_path, 4, 4)
    updates += changed.poll()
    assert updates[-1].rule_changes == (3,)
    for update in updates[1:]:
        for detail in ("short", "full"):
            said = " ".join(update.summary(detail).split())
            assert "were changed after 3 fields had been seen" in said
    lines = _lines(tmp_path)
    new = lines[lines["rule_set"] == 2]
    assert list(new["field"]) == [1, 2, 3, 4] and set(new["chosen_after"]) == {3}
    plans = [SamplingPlan.load(tmp_path / f"sampling_plan{n}.json") for n in ("", "_2")]
    assert [p.rules for p in plans] == [(FixedFOVStrategy(3),), (FixedFOVStrategy(2),)]
    # A later session with these rules still says it; going back is a change too.
    assert _live(tmp_path, FixedFOVStrategy(2)).poll()[-1].rule_changes == (3,)
    assert _live(tmp_path, FixedFOVStrategy(3)).poll()[-1].rule_changes == (3, 4)


def test_a_rule_only_watched_later_does_not_change_the_answer(tmp_path):
    _write(tmp_path, 1, 3)
    _live(tmp_path, FixedFOVStrategy(3)).poll()
    updates = _live(tmp_path, FixedFOVStrategy(3), watched=(FixedFOVStrategy(2),)).poll()
    assert updates[-1].rule_changes == ()
    lines = _lines(tmp_path)
    new = lines[lines["rule_set"] == 2].groupby("role")["chosen_after"].unique()
    assert new["decides"] == [0] and new["watched"] == [3]


def test_a_line_cut_by_a_stopped_write_is_written_again(tmp_path):
    _write(tmp_path, 1, 3)
    _live(tmp_path, FixedFOVStrategy(3)).poll()
    file = tmp_path / "decisions.csv"
    whole = file.read_bytes()
    file.write_bytes(whole[:-20])
    _live(tmp_path, FixedFOVStrategy(3)).poll()
    assert file.read_bytes() == whole


@pytest.mark.parametrize("other", ["columns", "fields"])
def test_a_file_of_another_acquisition_is_left_as_it_is(tmp_path, other):
    _write(tmp_path / "old", 5, 6)
    _live(tmp_path / "old", FixedFOVStrategy(3)).poll()
    new = tmp_path / "new"
    _write(new, 1, 2)
    found = b"a,b\n1,2\n"
    if other == "fields":
        found = (tmp_path / "old" / "decisions.csv").read_bytes()
    (new / "decisions.csv").write_bytes(found)
    with pytest.warns(UserWarning, match="not recorded"):
        updates = _live(new, FixedFOVStrategy(2)).poll()
    assert len(updates) == 2 and updates[-1].rule_changes == ()
    assert (new / "decisions.csv").read_bytes() == found


def test_a_file_that_cannot_be_written_never_stops_the_session(tmp_path, monkeypatch):
    from morphocoverage.workflows import _live_record

    _write(tmp_path, 1, 2)
    append = _live_record._append

    def locked(*_):
        raise PermissionError("open in another program")

    live = _live(tmp_path, FixedFOVStrategy(3))
    monkeypatch.setattr(_live_record, "_append", locked)
    with pytest.warns(UserWarning, match="tried again"):
        assert len(live.poll()) == 2
    monkeypatch.setattr(_live_record, "_append", append)
    _write(tmp_path, 3, 3)
    live.poll()
    assert list(_lines(tmp_path)["field"]) == [1, 2, 3]


def test_a_stop_says_how_many_repeats_were_seen(tmp_path):
    _write(tmp_path, 1, 2)
    live = _live(tmp_path, FixedFOVStrategy(2))
    said = " ".join(live.poll()[-1].summary().split())
    assert "1 biological repeat of drug seen so far" in said
    assert "nothing about whether a result would repeat" in said
    _write(tmp_path, 3, 4, "R2")
    waiting, stop = live.poll()
    assert stop._repeats.seen == 2 and "2 biological repeats of drug" in stop.summary()
    assert "biological repeats" not in waiting.summary()


@pytest.mark.parametrize("rule", [FixedObjectStrategy(50), FixedObservationStrategy(50)])
def test_a_number_of_cells_says_its_count_and_its_assumption(tmp_path, rule):
    _write(tmp_path, 1, 3)
    updates = _live(tmp_path, FixedFOVStrategy(9), watched=(rule,), min_fovs=1).poll()
    assert "unknown" not in updates[0].summary() and "≥50" in updates[0].summary()
    assert "independent" not in updates[0].summary()
    for detail in ("short", "full"):
        said = " ".join(updates[-1].summary(detail).split())
        assert "observations as independent" in said
    # The full text too: it said "n_objects = None".
    assert "= 60 (stop at >= 50" in " ".join(updates[-1].summary("full").split())


def test_a_number_of_objects_is_unknown_on_other_rows(tmp_path):
    _write(tmp_path, 1, 1)
    setup = Setup(
        readout="area",
        observation_unit="patch",
        rules=(FixedFOVStrategy(9),),
        watched_rules=(FixedObjectStrategy(50),),
    )
    [update] = LiveFolder(tmp_path, live_session(setup)).poll()
    assert "n_objects = None" in update.watched[0].explain()
    assert "unknown" in update.summary()


def test_a_planned_number_of_fields_names_its_limit(tmp_path):
    from morphocoverage import ObjectiveConfig

    _write(tmp_path, 1, 2)
    target = RareTarget(
        detection_probability=0.95, min_fov_occurrences=1, fov_incidence=0.5, phenotype="mitotic"
    )
    setup = Setup(readout="area", observation_unit="cell")
    session = live_session(
        setup,
        (FOVIncidencePlanStrategy(),),
        objective=ObjectiveConfig("rare_discovery", rare=target),
    )
    update = LiveFolder(tmp_path, session).poll()[-1]
    assert "2 fields" in update.summary() and "≥5" in update.summary()


def test_a_plan_keeps_its_watched_rules(tmp_path):
    setup = Setup(
        readout="area",
        rules=(FixedFOVStrategy(4),),
        watched_rules=(FixedObjectStrategy(50),),
        **COLUMNS,
    )
    plan = sampling_plan(setup, evidence=["Right in 6 of 6 wells."])
    assert SamplingPlan.from_json(plan.to_json()) == plan
    assert "Only shown: fixed 50 objects." in plan.summary()
    _write(tmp_path, 1, 1)
    updates = LiveFolder(tmp_path, live_session(plan)).poll()
    assert [r.config_id for r in updates[0].watched] == [plan.watched[0].config_id]
    # The folder keeps the very plan that was run, its evidence included.
    written = json.loads((tmp_path / "sampling_plan.json").read_text(encoding="utf-8"))
    assert written == json.loads(plan.to_json())


def test_tables_in_memory_show_the_watched_rules_too():
    setup = Setup(
        readout="area",
        rules=(FixedFOVStrategy(4),),
        watched_rules=(FixedFOVStrategy(1),),
        **COLUMNS,
    )
    fov = {"condition": "drug", "biological_repeat": "R1", "position_id": "p1"}
    objects = pd.DataFrame({"area": [1.0, 2.0], **fov})
    update = LiveTables(live_session(setup)).update(objects, pd.DataFrame([fov]))[0]
    assert update.watched[0].rule_decision is Decision.STOP and update._repeats.seen == 1


RARE = RareTarget(
    detection_probability=0.95, min_fov_occurrences=1, fov_incidence=0.5, phenotype="mitotic"
)
UNREADABLE = {
    "area_um2": FixedAreaStrategy(100.0, "area_um2"),
    "mitotic": RareIncidenceStrategy("mitotic", 1.0, 1.0, 0.05),
    "length": ScalarPrecisionStrategy("length", 0.05, "fov", "upper_95"),
}


@pytest.mark.parametrize("lacks", UNREADABLE)
def test_a_watched_rule_that_fails_never_blocks_the_others(tmp_path, lacks):
    from morphocoverage import ObjectiveConfig

    _write(tmp_path, 1, 3)
    setup = Setup(
        readout="area",
        observation_unit="cell",
        rules=(FixedFOVStrategy(2),),
        watched_rules=(UNREADABLE[lacks], FixedFOVStrategy(3)),
    )
    # The label is only read for a declared rare target.
    objective = ObjectiveConfig("distribution_rare", rare=RARE) if lacks == "mitotic" else None
    updates = LiveFolder(tmp_path, live_session(setup, objective=objective)).poll()
    assert [u.results[0].rule_decision for u in updates] == [
        Decision.CONTINUE,
        Decision.STOP,
        Decision.STOP,
    ]
    for update in updates:
        assert update.watched[0].decision is None and update.watched[0].rule_decision is None
        for detail in ("short", "full"):
            said = " ".join(update.summary(detail).split())
            assert "no answer: " in said and repr(lacks) in said
    assert updates[-1].watched[1].rule_decision is Decision.STOP
    lines = _lines(tmp_path)
    failed = lines[lines["config_id"] == UNREADABLE[lacks].config_id]
    assert list(failed["field"]) == [1, 2, 3] and set(failed["role"]) == {"watched"}
    assert failed["says"].str.startswith("no answer: ").all()
    assert failed["value"].isna().all() and failed["limit"].notna().all()


def test_a_watched_rule_answers_again_once_it_can():
    """The answer is the one a session without the failure gives: no field is forgotten."""
    rule = ScalarPrecisionStrategy("area", 0.05, "fov", "upper_95")
    setup = Setup(readout="area", rules=(FixedFOVStrategy(9),), watched_rules=(rule,), **COLUMNS)
    rng = np.random.default_rng(0)
    session, whole = live_session(setup), live_session(setup)
    for number in range(4):
        objects = pd.DataFrame({"area": rng.normal(100, 10, 20)})
        field = {"condition": "drug", "biological_repeat": "R1", "position_id": f"p{number}"}
        session.add_fov(objects, field)
        whole.add_fov(objects, field)
        if number == 1:  # as if the rule had failed at this field
            session.watched._replays.clear()
    found, expected = session.watched_results[0], whole.watched_results[0]
    assert found.rule_decision is not None
    assert found.without_timing() == expected.without_timing()


@pytest.mark.parametrize(
    "rule",
    [
        UNREADABLE["length"],
        FOVBootstrapStrategy("centroid", 1.0, None, 100, 0, 3, features=("area", "length")),
    ],
)
def test_a_feature_the_session_does_not_read_is_refused_before_any_field(rule):
    with pytest.raises(ValueError, match="needs the feature 'length'.*reads only area"):
        live_session(Setup(readout="area", rules=(rule,)))


def test_a_column_the_first_field_does_not_have_is_refused(tmp_path):
    _write(tmp_path, 1, 1)
    with pytest.raises(ValueError, match="needs the column 'area_um2'.*metadata"):
        _live(tmp_path, UNREADABLE["area_um2"]).poll()
    with pytest.raises(ValueError, match="needs the column 'mitotic'.*observations"):
        _live(tmp_path, UNREADABLE["mitotic"]).poll()


def test_a_rule_that_counts_cells_may_not_decide_in_a_live_session():
    from morphocoverage import workflows

    per_cell = ScalarPrecisionStrategy("area", 0.05, "object", "upper_95")
    for rule in (FixedObjectStrategy(50), per_cell):
        setup = Setup(readout="area", rules=(rule,), **COLUMNS)
        plan = SamplingPlan.from_json(sampling_plan(setup).to_json())
        for given in (setup, plan):
            with pytest.raises(ValueError, match="counts cells.*samples fields. Give it as"):
                workflows.live_session(given)
    live_session(Setup(readout="area", observation_unit="cell"))  # the default pair


def test_every_field_in_the_folder_counts_as_seen_when_a_rule_is_changed(tmp_path):
    _write(tmp_path, 1, 5)
    first = _live(tmp_path, FixedFOVStrategy(2))
    assert len(first.watch(until_stop=True, timeout=0, on_update=None)) == 2
    assert set(_lines(tmp_path)["chosen_after"]) == {0}
    # Three more fields were measured; the first session never judged them.
    for _ in range(2):  # and a later session reads the same number back
        assert _live(tmp_path, FixedFOVStrategy(3)).poll()[-1].rule_changes == (5,)
    lines = _lines(tmp_path)
    assert set(lines.loc[lines["rule_set"] == 2, "chosen_after"]) == {5}


def test_the_fields_seen_are_read_back_when_a_rule_was_only_taken_away(tmp_path):
    """The rule that stays keeps its own ``chosen_after``, so no line said when the change was."""
    _write(tmp_path, 1, 6)
    both = (FixedFOVStrategy(2), FixedFOVStrategy(3))
    first = _live(tmp_path, *both)
    assert len(first.watch(max_fovs=2, timeout=0, on_update=None)) == 2
    for _ in range(2):  # the session that changes the rules, and a later one
        assert _live(tmp_path, FixedFOVStrategy(3)).poll()[-1].rule_changes == (6,)
    lines = _lines(tmp_path)
    assert dict(lines.groupby("rule_set")["rule_set_after"].first()) == {1: 0, 2: 6}
    assert set(lines["chosen_after"]) == {0}


def test_a_stop_on_the_average_alone_does_not_contradict_itself(tmp_path):
    """A plateau of the average and of the spread, where a stop needs the average only."""
    for number, spread in enumerate((1, 1, 1, 30), 1):
        write_fov(
            tmp_path,
            pd.DataFrame({"area": [100.0 - spread, 100.0, 100.0 + spread] * 5}),
            {"condition": "drug", "position_id": f"p{number}", "order": number},
        )
    rule = DescriptorPlateauStrategy("area", 1.0, 2, "order", ("mean", "sd"))
    setup = Setup(readout="area", observation_unit="cell", rules=(rule,))
    session = live_session(setup)
    update = LiveFolder(tmp_path, session, metadata_dtypes={"order": int}).poll()[-1]
    assert update.results[0].decision is Decision.STOP
    assert update.results[0].rule_decision is Decision.CONTINUE
    said = " ".join(update.summary().split())
    assert "stop: enough fields here for the average of area, all this session was asked" in said
    assert "does not yet say" not in said


def _wells(folder, *wells):
    """Fields of ``(repeat, well, how many)``, numbered through."""
    number = len(list((folder / "objects").glob("*"))) if (folder / "objects").exists() else 0
    for repeat, well, fields in wells:
        for _ in range(fields):
            number += 1
            area = np.random.default_rng(number).normal(100, 10, 20)
            place = {"biological_repeat": repeat, "technical_repeat": well}
            metadata = {"condition": "drug", **place, "position_id": f"p{number}"}
            write_fov(folder, pd.DataFrame({"area": area}), metadata)


def _said(update, detail="short"):
    return " ".join(update.summary(detail).split())


def test_the_word_stop_waits_for_every_planned_repeat(tmp_path):
    _wells(tmp_path, ("R1", "A1", 2), ("R1", "A2", 1), ("R2", "A1", 2), ("R3", "A1", 2))
    live = _live(tmp_path, FixedFOVStrategy(2), planned_repeats=3)
    updates = live.watch(until_stop=True, timeout=0, on_update=None)
    assert len(updates) == 7  # until_stop: not after the first well, nor with a well missing
    first, last = _said(updates[1]), _said(updates[6])
    assert "— enough in this well, repeat 1 of 3: the rule says enough" in first
    assert "stop" not in first.split("rule says")[0]
    # Every repeat was seen, and one well of the first still waits.
    assert "repeat 3 of 3 (not yet: drug · repeat R1 · A2)" in last and "— stop" not in last
    _wells(tmp_path, ("R1", "A2", 1))
    (done,) = live.watch(until_stop=True, timeout=0, on_update=None)
    assert "— stop, repeat 1 of 3: the rule says enough" in _said(done)
    lines = _lines(tmp_path)
    assert list(lines["answer"]) == ["continue", "enough", "continue"] + (
        ["continue", "enough"] * 2 + ["stop"]
    )
    assert set(lines["planned_repeats"]) == {3}
    assert list(lines["repeat_number"]) == [1, 1, 1, 2, 2, 3, 3, 1]


@pytest.mark.parametrize("planned, needed", [(1, True), (2, True), (3, False)])
def test_a_stop_with_fewer_than_three_repeats_still_asks_for_more(tmp_path, planned, needed):
    _wells(tmp_path, *[(f"R{n}", "A1", 9) for n in range(1, planned + 1)])
    setup = Setup(readout="area", observation_unit="cell", planned_repeats=planned)
    stop = LiveFolder(tmp_path, live_session(setup)).poll()[-1]
    said = _said(stop)
    assert f"— stop, repeat {planned} of {planned}: enough fields here" in said
    assert ("whether the result repeats needs more biological repeats" in said) == needed


@pytest.mark.parametrize("detail", ["short", "full"])
def test_a_stop_on_pooled_repeats_says_that_nothing_is_known_of_another_one(tmp_path, detail):
    _wells(tmp_path, ("R1", "A1", 2), ("R2", "A1", 2), ("R3", "A1", 2))
    setup = Setup(
        readout="area",
        observation_unit="cell",
        group_cols=("condition",),
        rules=(FixedFOVStrategy(2),),
        planned_repeats=3,
    )
    said = _said(LiveFolder(tmp_path, live_session(setup)).poll()[-1], detail)
    assert "3 biological repeats are judged as one group" in said
    assert "nothing about whether a result would repeat in another biological repeat" in said


def test_the_full_text_calls_an_overall_stop_what_the_headline_calls_it(tmp_path):
    _wells(tmp_path, ("R1", "A1", 9))
    setup = Setup(readout="area", observation_unit="cell", planned_repeats=3)
    said = _said(LiveFolder(tmp_path, live_session(setup)).poll()[-1], "full")
    assert "Overall (population objective): enough in this well, repeat 1 of 3;" in said
    assert "objective): stop" not in said


@pytest.mark.parametrize("detail", ["short", "full"])
def test_a_stop_on_fields_that_name_no_repeat_says_nothing_repeats(tmp_path, detail):
    for number in (1, 2):
        table = pd.DataFrame({"area": [100.0, 101.0]})
        write_fov(tmp_path, table, {"condition": "drug", "position_id": f"p{number}"})
    said = _said(_live(tmp_path, FixedFOVStrategy(2)).poll()[-1], detail)
    assert "— stop: " in said and "fields name no biological repeat: the stop is" in said
    assert "nothing about whether a result would repeat in another biological repeat" in said


def test_no_decision_depends_on_the_planned_repeats(tmp_path):
    _wells(tmp_path, ("R1", "A1", 6), ("R1", "A2", 6), ("R2", "A1", 6))
    kept = []
    for planned in (None, 1, 3):
        session = live_session(
            Setup(readout="area", observation_unit="cell", planned_repeats=planned)
        )
        results = [r for u in LiveFolder(tmp_path, session).poll() for r in u.results]
        kept.append([(r.decision, r.evidence.quantities) for r in results])
        for file in tmp_path.glob("*.json"):
            file.unlink()
        (tmp_path / "decisions.csv").unlink()
    assert kept[0] == kept[1] == kept[2]


def test_the_whole_repeat_is_judged_beside_its_wells(tmp_path):
    """The second answer is what a session of whole repeats gives on the same fields."""
    _wells(tmp_path, ("R1", "A1", 4), ("R1", "A2", 3))
    setup = Setup(readout="area", observation_unit="cell", planned_repeats=3)
    update = LiveFolder(tmp_path, live_session(setup)).poll()[-1]
    (tmp_path / "decisions.csv").unlink()
    whole = Setup(readout="area", observation_unit="cell", group_cols=COLUMNS["group_cols"])
    alone = LiveFolder(tmp_path, live_session(whole)).poll()[-1]
    assert [r.evidence.quantities for r in update._repeats.results] == [
        r.evidence.quantities for r in alone.results
    ]
    for detail in ("short", "full"):
        said = _said(update, detail)
        assert (
            "This well: ⏳ not yet · repeat R1 (its 2 wells together, 7 fields): ✅ enough" in said
        )


def test_repeats_pooled_in_one_group_are_warned_of(tmp_path):
    _wells(tmp_path, ("R1", "A1", 2), ("R2", "A1", 1), ("R3", "A1", 1))
    live = _live(tmp_path, FixedFOVStrategy(2), planned_repeats=3, group_cols=("condition",))
    with pytest.warns(UserWarning, match="2 biological repeats are judged as one group"):
        updates = live.poll()
    assert "enough here, 1 repeat seen of 3 planned" in _said(updates[1])
    assert "stop, 3 repeats seen of 3 planned" in _said(updates[3])
    for update in updates[1:]:
        assert "Add it to group_cols" in _said(update) and "Add it" in _said(update, "full")


def test_planned_repeats_need_fields_that_name_theirs(tmp_path):
    write_fov(tmp_path, pd.DataFrame({"area": [1.0]}), {"condition": "drug", "position_id": "1"})
    with pytest.raises(ValueError, match="the first field has no biological_repeat"):
        _live(tmp_path, FixedFOVStrategy(2), planned_repeats=3).poll()
    for wrong in (0, 2.5, True, "3"):
        with pytest.raises(ValueError, match="number of biological repeats you plan"):
            Setup(readout="area", planned_repeats=wrong)


def test_another_number_of_planned_repeats_is_recorded_as_a_change(tmp_path):
    _wells(tmp_path, ("R1", "A1", 2))
    _live(tmp_path, FixedFOVStrategy(2), planned_repeats=3).poll()
    update = _live(tmp_path, FixedFOVStrategy(2), planned_repeats=1).poll()[-1]
    assert "— stop, repeat 1 of 1" in _said(update)
    assert update.rule_changes == ()  # the rules are the same
    lines = _lines(tmp_path)
    assert list(lines["planned_repeats"]) == [3, 3, 1, 1] and list(lines["rule_set"]) == [
        1,
        1,
        2,
        2,
    ]
    plan = SamplingPlan.load(tmp_path / "sampling_plan_2.json")
    assert plan.setup.planned_repeats == 1 and "Biological repeats planned: 1" in plan.summary()
