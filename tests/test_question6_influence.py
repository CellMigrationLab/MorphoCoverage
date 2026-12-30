"""“Any issues with your measurements?”: a field's influence scales with its group (owner,
2026-10-05).

On the owner's ECM data, 3-5 images a group, leaving almost any image out moved its group's
mean by the fixed 10%, so 91 of 236 images were listed. A field is now listed only when its
leave-one-out change is also more than 3 robust SDs from its group's median change
(``inspection.stands_out``), and a group of fewer than 4 fields is not judged, named once.
The report's influence reads the values the contrast compared, raw with several controls.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from _helpers_sampling_unit import _three
from ecm_design import CONTROLS, MASTER, PARENTS, tables

from morphocoverage._unpaired import influence_note
from morphocoverage.retrospective import Summary, inspect_fovs
from morphocoverage.retrospective.inspection import stands_out
from morphocoverage.retrospective.report_status import inspect_status
from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.workflows import Setup, report
from morphocoverage.workflows._result_influence import influence_on_result, with_result_influence

PLANTED = "drug_r1_0"


def _noisy(fields: dict[str, int], cv: float = 0.4, seed: int = 2) -> tuple:
    """``ctrl`` and ``drug`` in 3 repeats, ``fields[repeat]`` fields a group whose means
    vary by ``cv`` between fields (log-normal), 10 cells a field; field ``drug_r1_0`` holds
    4 times the others' values."""
    rng = np.random.default_rng(seed)
    rows, fovs = [], []
    for repeat, n in fields.items():
        for condition in ("ctrl", "drug"):
            for field in range(n):
                key = {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "position_id": f"{condition}_{repeat}_{field}",
                }
                fovs.append(key)
                level = 10.0 * rng.lognormal(0.0, cv) * (4 if key["position_id"] == PLANTED else 1)
                rows += [{**key, "x": v} for v in rng.normal(level, 0.5, 10)]
    return pd.DataFrame(rows), pd.DataFrame(fovs)


def _on_result(objects: pd.DataFrame, fovs: pd.DataFrame, **kwargs):
    setup = Setup(readout="x", control={"condition": "ctrl"}, observation_unit="cell")
    contrast = condition_contrast(
        objects, fovs, feature="x", control=setup.control, observation_unit="cell"
    )
    inspection = inspect_fovs(objects, fovs, feature_cols=["x"], **setup.common)
    return with_result_influence(inspection, objects, fovs, contrast, setup, **kwargs)


def _flagged(result) -> set[str]:
    frame = result.fovs
    return set(frame.loc[frame["reason"] == "influence", "position_id"]) if len(frame) else set()


def test_a_change_stands_out_by_its_distance_from_the_groups_median_change():
    # A lone field 4 times the others moves the mean n - 1 times as much as a typical
    # field: never 3 times the median change in a group of 4, but far in robust SDs.
    values = np.array([10.0, 11.0, 9.5, 40.0])
    mean = values.mean()
    changes = ((4 * mean - values) / 3 - mean) / mean
    assert not abs(changes[3]) > 3 * np.median(np.abs(changes))
    assert list(stands_out(changes)) == [False, False, False, True]
    assert stands_out(changes, None).all()  # the threshold alone
    spread = np.array([5.0, 14.0, 9.0, 12.0, 7.0])  # noisy fields, none apart
    changes = ((5 * spread.mean() - spread) / 4 - spread.mean()) / spread.mean()
    assert (np.abs(changes) >= 0.10).sum() == 2 and not stands_out(changes).any()


def test_in_small_noisy_groups_only_the_planted_field_sways_the_result():
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 4})
    before = _flagged(_on_result(objects, fovs, spread=None))
    assert PLANTED in before and len(before) > 5  # the 10% alone: noise
    result = _on_result(objects, fovs)
    assert _flagged(result) == {PLANTED}
    assert result.settings["influence_spread"] == 3.0
    assert result.settings["skipped_small"] == []


def test_groups_of_fewer_than_four_fields_are_named_once_as_not_judged():
    objects, fovs = _noisy({"r1": 5, "r2": 3, "r3": 3})
    result = _on_result(objects, fovs)
    assert _flagged(result) == {PLANTED}
    small = result.settings["skipped_small"]
    assert len(small) == 4 and {s["reason"] for s in small} == {"fewer than 4 fields"}
    text = " ".join(result.summary().split())
    said = "Not checked whether one field changes the result: fewer than 4 fields in "
    said += "4 groups (ctrl · repeat r2,"
    assert text.count(said) == 1
    full = " ".join(result.summary(detail="full").split())
    assert (
        "Not checked whether one field changes the result: fewer than 4 fields in ctrl · repeat r2"
        in full
    )


def _says_checked(text: str) -> bool:
    """Whether a text claims that influence was checked (``(influence, count checked)``)."""
    return bool(re.search(r"\binfluence\b[^.()]*\bchecked\)", " ".join(text.split())))


def test_when_every_group_is_too_small_influence_is_not_checked_and_the_report_says_so():
    # Three fields a group: no field could be weighed (owner decision 13, 15 December 2026, #725).
    objects, fovs = _noisy({"r1": 3, "r2": 3, "r3": 3})
    result = _on_result(objects, fovs)
    assert "influence" not in result.settings["checked"]
    assert result.settings["checked"] == ["count"]
    assert len(result.settings["skipped_small"]) == 6 and result.fovs.empty
    short, full = result.summary(), result.summary(detail="full")
    for text in (short, full):
        flat = " ".join(text.split())
        assert not _says_checked(flat)
        assert (
            "Not checked whether one field changes the result: no group could be tested by leaving "
            "one field out (fewer than 4 fields in 6 groups)."
        ) in flat
    headline = inspect_status(result)[1]
    assert headline == (
        "no field stands out; influence not checked: no group could be tested by leaving one "
        "field out (fewer than 4 fields in 6 groups)"
    )


def test_when_every_mean_is_zero_influence_is_not_checked_and_the_report_says_so():
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 5})
    objects = objects.assign(x=0.0)
    result = _on_result(objects, fovs)
    assert "influence" not in result.settings["checked"]
    assert len(result.settings["skipped_summaries"]) == 6
    flat = " ".join(result.summary().split())
    assert (
        "Not checked whether one field changes the result: no group could be tested by leaving one "
        "field out (a mean of 0 in 6 groups)."
    ) in flat
    assert not _says_checked(flat)
    assert inspect_status(result)[1].startswith("no field stands out; influence not checked:")


def test_when_one_group_is_weighed_influence_is_checked_and_the_others_are_named():
    objects, fovs = _noisy({"r1": 5, "r2": 3, "r3": 3})
    result = _on_result(objects, fovs)
    assert "influence" in result.settings["checked"]
    assert len(result.settings["skipped_small"]) == 4
    assert "not checked: no group" not in " ".join(result.summary(detail="full").split())
    # A mean of 0 in one group, the rest weighed: checked too.
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 5})
    zero = (objects["condition"] == "drug") & (objects["biological_repeat"] == "r1")
    objects.loc[zero, "x"] = 0.0
    result = _on_result(objects, fovs)
    assert "influence" in result.settings["checked"]
    assert len(result.settings["skipped_summaries"]) == 1


def test_with_four_fields_a_group_influence_is_checked():
    objects, fovs = _noisy({"r1": 4, "r2": 4, "r3": 4})
    result = _on_result(objects, fovs)
    assert "influence" in result.settings["checked"]
    assert result.settings["skipped_small"] == []
    flat = " ".join(result.summary().split())
    assert "Not checked whether one field changes the result: no group" not in flat
    assert list(result.fovs["reason"].unique()) == ["influence"]  # weighed: the planted field


def _without_control(objects, fovs, repeat="r3"):
    """``objects`` and ``fovs`` without the control of ``repeat``: its drug group has no result
    to sway (unpaired), while the other repeats hold both."""
    return tuple(
        t[~((t["condition"] == "ctrl") & (t["biological_repeat"] == repeat))]
        for t in (objects, fovs)
    )


def _mix_small_with_unpaired():
    return _without_control(*_noisy({"r1": 3, "r2": 3, "r3": 5}))


def _mix_small_with_one_repeat():
    return _with_lone(*_noisy({"r1": 3, "r2": 3, "r3": 3}))


def _mix_small_with_negative_values():
    objects, fovs = _noisy({"r1": 3, "r2": 3, "r3": 3})
    negative = (objects["condition"] == "ctrl") & (objects["biological_repeat"] == "r3")
    return objects.assign(x=objects["x"].where(~negative, objects["x"] - 100.0)), fovs


def _mix_zero_with_unpaired():
    objects, fovs = _without_control(*_noisy({"r1": 5, "r2": 5, "r3": 5}))
    zero = objects["biological_repeat"].isin(["r1", "r2"])
    return objects.assign(x=objects["x"].where(~zero, 0.0)), fovs


MIXES = {
    "small and unpaired": (
        _mix_small_with_unpaired,
        ["fewer than 4 fields in 4 groups", "no condition and its control together in the same"],
    ),
    "small and one paired repeat": (
        _mix_small_with_one_repeat,
        ["fewer than 4 fields in 6 groups", "one paired biological repeat for drugB"],
    ),
    "small and negative values": (
        _mix_small_with_negative_values,
        ["fewer than 4 fields in 5 groups", "negative values in 1 group"],
    ),
    "zero and unpaired": (
        _mix_zero_with_unpaired,
        ["a mean of 0 in 4 groups", "no condition and its control together in the same"],
    ),
}


@pytest.mark.parametrize("mix", MIXES)
def test_mixed_reasons_are_all_said_and_the_headline_short_and_full_text_agree(mix):
    # Some groups compared but none weighed, the others set aside for another reason: the
    # headline never names only one reason (#725): all three say not checked, with every reason.
    build, reasons = MIXES[mix]
    result = _on_result(*build())
    assert "influence" not in result.settings["checked"]
    headline = inspect_status(result)[1]
    assert headline.startswith("no field stands out; influence not checked: no group could be")
    for text in (
        headline,
        *(" ".join(result.summary(detail=d).split()) for d in ("short", "full")),
    ):
        assert not _says_checked(text)
        for reason in reasons:
            assert reason in text
    why = headline.split("influence not checked: ", 1)[1]
    for text in (result.summary(), result.summary(detail="full")):
        flat = " ".join(text.split())
        assert (
            f"Not checked whether one field changes the result: {why}." in flat
        )  # the same reasons
    assert "influence not assessed" not in headline


def test_the_field_weighted_summary_follows_the_same_rule():
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 3})
    common = {"feature_cols": ["x"], "summaries": [Summary("x", "mean")], "count_ratio": None}
    old = inspect_fovs(objects, fovs, influence_spread=None, **common)
    result = inspect_fovs(objects, fovs, **common)
    assert len(_flagged(old)) > 3 and _flagged(result) == {PLANTED}
    assert len(result.settings["skipped_small"]) == 2
    with pytest.raises(ValueError, match="influence_spread"):
        inspect_fovs(objects, fovs, influence_spread=0, **common)


def test_with_several_controls_the_influence_reads_the_raw_values_the_contrast_compares():
    # The report used to pass the values normalised to each control while the contrast
    # holds raw means, so every field "lowered" its mean by a made-up share.
    objects, fovs = tables(cells=4)
    objects = objects.drop(columns="technical_repeat")
    fovs = fovs.drop(columns="technical_repeat")
    bright = objects["fov_id"] == "VEC_SiFBN2_R2_w0_f0"
    objects.loc[bright, "area"] *= 3
    setup = Setup(
        readout="area",
        features=("area",),
        control=CONTROLS,
        control_parents=PARENTS,
        master_control=MASTER,
        observation_unit="cell",
        normalize="control_mean",
        fov_col="fov_id",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup)
    found = result.results["inspection"].fovs
    found = found[found["reason"] == "influence"]
    assert list(found["fov_id"]) == ["VEC_SiFBN2_R2_w0_f0"]
    group = objects[(objects["condition"] == "VEC_SiFBN2") & (objects["biological_repeat"] == "R2")]
    mean, total = group["area"].mean(), len(group)
    expected = (mean * total - objects.loc[bright, "area"].sum()) / (total - bright.sum()) / mean
    assert found["value"].iloc[0] == pytest.approx(expected - 1)


def test_a_field_is_influential_when_it_moves_the_result():
    objects, fovs = _three({"drug": 12.0})
    # One drug field three times as bright: it lifts its repeat's mean of cells.
    bright = objects["position_id"] == "drug_r1_0"
    objects.loc[bright, "x"] *= 3
    setup = Setup(readout="x", control={"condition": "ctrl"}, observation_unit="cell")
    contrast = condition_contrast(
        objects, fovs, feature="x", control=setup.control, observation_unit="cell"
    )
    inspection = inspect_fovs(objects, fovs, feature_cols=["x"], **setup.common)
    result = with_result_influence(inspection, objects, fovs, contrast, setup)
    found = result.fovs[result.fovs["reason"] == "influence"]
    assert list(found["position_id"]) == ["drug_r1_0"]
    detail = found["detail"].iloc[0]
    assert "removing it lowers drug's mean of x in this repeat" in detail
    assert "its change against the control goes from ×" in detail
    assert result.settings["influence_on"] == "result"
    assert result.settings["influence_of"] == "x"


def _influence(objects, fovs, control):
    setup = Setup(readout="x", control=control, observation_unit="cell")
    contrast = condition_contrast(
        objects, fovs, feature="x", control=control, observation_unit="cell"
    )
    inspection = inspect_fovs(objects, fovs, feature_cols=["x"], **setup.common)
    return with_result_influence(inspection, objects, fovs, contrast, setup)


def test_a_centred_readout_is_not_judged_by_relative_change():
    objects, fovs = _three()
    objects["x"] = objects["x"] - 10.0  # centred near 0: a relative change explodes
    result = _influence(objects, fovs, {"condition": "ctrl"})
    assert result.fovs.empty or not (result.fovs["reason"] == "influence").any()
    reasons = {entry["reason"] for entry in result.settings["skipped_summaries"]}
    assert reasons == {"has negative values, so a relative change is undefined"}


def test_a_mean_of_zero_is_recorded_as_not_checked():
    objects, fovs = _three()
    zero = (objects["condition"] == "drug") & (objects["biological_repeat"] == "r1")
    objects.loc[zero, "x"] = 0.0
    result = _influence(objects, fovs, {"condition": "ctrl"})
    [entry] = result.settings["skipped_summaries"]
    assert entry["reason"] == "is 0 here, so a relative change is undefined"
    assert "drug" in entry["group"] and "r1" in entry["group"]


def test_a_field_outside_a_two_column_control_is_not_a_control_field():
    rows, fovs = [], []
    rng = np.random.default_rng(4)
    for repeat in ("r1", "r2", "r3"):
        for condition, well in (("ctrl", "A"), ("ctrl", "B"), ("drug", "A")):
            for field in range(4):
                key = {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "technical_repeat": well,
                    "position_id": f"{condition}{well}_{repeat}_{field}",
                }
                fovs.append(key)
                shift = 30.0 if (condition, well) == ("ctrl", "B") else 10.0
                rows += [{**key, "x": v} for v in rng.normal(shift, 1.0, 20)]
    objects, fovs = pd.DataFrame(rows), pd.DataFrame(fovs)
    result = _influence(objects, fovs, {"condition": "ctrl", "technical_repeat": "A"})
    flagged = result.fovs[result.fovs["reason"] == "influence"] if len(result.fovs) else []
    # Well B of ctrl is not the declared control: none of its fields is scored as one.
    assert not len(flagged) or not flagged["position_id"].str.startswith("ctrlB").any()


def test_without_repeats_the_influence_stays_on_the_summary():
    objects, fovs = _three()
    pooled = objects.drop(columns=["biological_repeat", "repeat_group"], errors="ignore")
    contrast = condition_contrast(
        pooled,
        fovs.drop(columns=["biological_repeat", "repeat_group"], errors="ignore"),
        feature="x",
        control={"condition": "ctrl"},
        observation_unit="cell",
        repeat_col=None,
    )
    assert not influence_on_result(contrast)


def test_a_group_without_a_comparison_in_its_repeat_is_named_never_checked_473():
    # Paired r1-r3 plus a drug-only r4: r4 has no result to sway, so it is named as not
    # judged; the paired repeats keep influence checked.
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 5, "r4": 5})
    alone = (objects["biological_repeat"] == "r4") & (objects["condition"] == "ctrl")
    objects = objects[~alone]
    fovs = fovs[~((fovs["biological_repeat"] == "r4") & (fovs["condition"] == "ctrl"))]
    result = _on_result(objects, fovs)
    assert "influence" in result.settings["checked"]
    unpaired = result.settings["skipped_unpaired"]
    assert [entry["label"] for entry in unpaired] == ["drug · repeat r4"]
    text = " ".join(result.summary().split())
    assert "Not checked in drug · repeat r4 whether one field" in text
    # No repeat holds both: influence is not checked at all.
    split = objects.assign(repeat_group=objects["condition"] + "_" + objects["repeat_group"])
    fields = fovs.assign(repeat_group=fovs["condition"] + "_" + fovs["repeat_group"])
    nothing = _on_result(split, fields)
    assert "influence" not in nothing.settings["checked"]
    assert len(nothing.settings["skipped_unpaired"]) == 7  # r4 holds the drug only
    assert "(influence" not in nothing.summary()


def test_a_comparison_without_a_mean_on_one_side_is_named_with_its_own_reason_473():
    # r1 holds both conditions, but its control has no readout value: the comparison lacks a
    # mean, which is not "no condition and its control together".
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 5})
    objects.loc[(objects["biological_repeat"] == "r1") & (objects["condition"] == "ctrl"), "x"] = (
        np.nan
    )
    result = _on_result(objects, fovs)
    assert result.settings["skipped_unpaired"] == []
    missing = result.settings["skipped_summaries"]
    assert {entry["label"] for entry in missing} == {"ctrl · repeat r1", "drug · repeat r1"}
    assert {entry["reason"] for entry in missing} == {
        "has no value on one side of this repeat's comparison"
    }
    assert "influence" in result.settings["checked"]  # r2 and r3 are judged


def test_a_control_only_repeat_is_named_as_not_judged_473():
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 5, "r4": 5})
    drug = (objects["biological_repeat"] == "r4") & (objects["condition"] == "drug")
    objects = objects[~drug]
    fovs = fovs[~((fovs["biological_repeat"] == "r4") & (fovs["condition"] == "drug"))]
    result = _on_result(objects, fovs)
    assert [e["label"] for e in result.settings["skipped_unpaired"]] == ["ctrl · repeat r4"]
    assert "influence" in result.settings["checked"]


@pytest.mark.parametrize("unpaired_repeat", [False, True])
def test_one_paired_repeat_is_named_never_checked_711(unpaired_repeat):
    # n = 1: one repeat holds a condition and its control, so the result is that repeat's
    # change alone; with a drug-only repeat beside it, that repeat is no comparison either.
    objects, fovs = _noisy({"r1": 5, "r2": 5} if unpaired_repeat else {"r1": 5})
    if unpaired_repeat:
        alone = (objects["biological_repeat"] == "r2") & (objects["condition"] == "ctrl")
        objects = objects[~alone]
        fovs = fovs[~((fovs["biological_repeat"] == "r2") & (fovs["condition"] == "ctrl"))]
    result = _on_result(objects, fovs, spread=None)
    assert "influence" not in result.settings["checked"]
    assert not _flagged(result)  # the planted field is not judged
    one = result.settings["skipped_one_repeat"]
    assert [e["label"] for e in one] == ["ctrl · repeat r1", "drug · repeat r1"]
    assert len(result.settings["skipped_unpaired"]) == int(unpaired_repeat)


def _with_lone(objects: pd.DataFrame, fovs: pd.DataFrame, repeats=("r1",)) -> tuple:
    """``drugB`` beside ``ctrl`` and ``drug``: a copy of drug's fields in ``repeats`` only."""

    def lone(frame: pd.DataFrame) -> pd.DataFrame:
        keep = (frame["condition"] == "drug") & frame["biological_repeat"].isin(repeats)
        copy = frame[keep].assign(condition="drugB")
        copy["position_id"] = "B" + copy["position_id"]
        return pd.concat([frame, copy], ignore_index=True)

    return lone(objects), lone(fovs)


def test_a_condition_paired_in_one_repeat_is_not_judged_beside_others_714():
    # drug is paired with ctrl in 3 repeats, drugB in r1 only (n = 1): drugB is not judged and
    # named, drug still is, and ctrl of r1 is judged against drug only.
    objects, fovs = _with_lone(*_noisy({"r1": 5, "r2": 5, "r3": 4}))
    result = _on_result(objects, fovs)
    settings = result.settings
    assert "influence" in settings["checked"]
    assert [e["label"] for e in settings["skipped_one_repeat"]] == ["drugB · repeat r1"]
    assert settings["one_repeat_conditions"] == ["drugB"]
    assert {e["reason"] for e in settings["skipped_one_repeat"]} == {
        "only one repeat has both drugB and its control"
    }
    assert PLANTED in _flagged(result)  # drug's planted field is still judged
    assert not any(p.startswith("B") for p in _flagged(result))
    _, headline = inspect_status(result)
    assert headline.endswith("; influence not assessed for drugB: one paired biological repeat")
    text = " ".join(result.summary().split())
    assert "Not checked in drugB · repeat r1 whether one field" in text


def test_a_planted_control_field_is_named_with_the_condition_it_sways_714():
    # The control of r1 is shared by drug (3 repeats) and drugB (r1 only, not judged). Its
    # planted field has fewer cells than the others, so the mean is over cells, not fields.
    objects, fovs = _with_lone(*_noisy({"r1": 5, "r2": 5, "r3": 4}, cv=0.05))
    objects.loc[objects["position_id"].isin([PLANTED, f"B{PLANTED}"]), "x"] /= 4
    field = "ctrl_r1_0"
    planted = objects["position_id"] == field
    objects.loc[planted, "x"] *= 8
    objects = objects.drop(objects.index[planted][5:])
    # drugB's change is the larger one, and must not be the one named.
    objects.loc[objects["condition"] == "drugB", "x"] *= 3
    result = _on_result(objects, fovs)
    assert _flagged(result) == {field}
    frame = result.fovs
    detail = frame.loc[frame["position_id"] == field, "detail"].iloc[0]
    r1 = objects[objects["biological_repeat"] == "r1"]
    control = r1[r1["condition"] == "ctrl"]
    drug = r1.loc[r1["condition"] == "drug", "x"].mean()
    others = [
        g.loc[g["condition"] == "drug", "x"].mean() / g.loc[g["condition"] == "ctrl", "x"].mean()
        for r, g in objects.groupby("biological_repeat")
        if r != "r1"
    ]
    kept = control.loc[control["position_id"] != field, "x"].mean()
    before, after = (
        np.exp(np.mean(np.log([drug / mean, *others]))) for mean in (control["x"].mean(), kept)
    )
    assert "drugB" not in detail
    assert f"from ×{before:.2f} to ×{after:.2f}" in detail


def test_a_control_held_only_by_lone_conditions_is_named_too_714():
    # r4 holds ctrl and drugB only: drugB has one paired repeat, so ctrl of r4 sways nothing.
    objects, fovs = _noisy({"r1": 5, "r2": 5, "r3": 5, "r4": 5})
    objects, fovs = _with_lone(objects, fovs, ("r4",))
    gone = (objects["condition"] == "drug") & (objects["biological_repeat"] == "r4")
    objects = objects[~gone]
    fovs = fovs[~((fovs["condition"] == "drug") & (fovs["biological_repeat"] == "r4"))]
    settings = _on_result(objects, fovs).settings
    assert "influence" in settings["checked"]
    assert [e["label"] for e in settings["skipped_one_repeat"]] == [
        "ctrl · repeat r4",
        "drugB · repeat r4",
    ]
    assert settings["one_repeat_conditions"] == ["drugB"]


def test_every_condition_with_two_paired_repeats_names_none_714():
    objects, fovs = _with_lone(*_noisy({"r1": 5, "r2": 5, "r3": 5}), ("r1", "r2"))
    settings = _on_result(objects, fovs).settings
    assert settings["skipped_one_repeat"] == [] and settings["one_repeat_conditions"] == []
    assert "influence" in settings["checked"]


def test_conditions_each_paired_in_a_different_single_repeat_are_named_714():
    # drug paired in r1 only, drugB in r2 only: two repeats, but each comparison n = 1.
    objects, fovs = _with_lone(*_noisy({"r1": 5, "r2": 5}), ("r2",))
    drop_o = (objects["condition"] == "drug") & (objects["biological_repeat"] == "r2")
    drop_f = (fovs["condition"] == "drug") & (fovs["biological_repeat"] == "r2")
    settings = _on_result(objects[~drop_o], fovs[~drop_f]).settings
    assert "influence" not in settings["checked"]
    assert settings["one_repeat_conditions"] == ["drug", "drugB"]
    assert influence_note(settings) == (
        "influence not assessed for drug and drugB: one paired biological repeat"
    )


def test_a_lone_comparison_is_named_even_when_its_group_is_set_aside_otherwise():
    # drugB, paired in r1 only, holds negative values: its group is set aside for its sign
    # before the one-repeat bookkeeping, and ctrl of r1 is held by drug too, so no group
    # named drugB; the comparison itself still has one paired repeat and is named.
    objects, fovs = _with_lone(*_noisy({"r1": 5, "r2": 5, "r3": 4}))
    lone = objects["condition"] == "drugB"
    objects.loc[lone, "x"] = -objects.loc[lone, "x"]
    result = _on_result(objects, fovs)
    settings = result.settings
    assert settings["one_repeat_conditions"] == ["drugB"]
    assert [e["reason"] for e in settings["skipped_summaries"]] == [
        "has negative values, so a relative change is undefined"
    ]
    _, headline = inspect_status(result)
    assert "influence not assessed for drugB: one paired biological repeat" in headline
