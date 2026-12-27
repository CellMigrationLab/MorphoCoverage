"""An unpaired design: no biological repeat holds both a condition and its control.

Two conditions from different patients, each patient a biological repeat with 3 cores (the
fields), a valid ``repeat_group``: MorphoCoverage tests a condition only against the control
of the same repeat, so nothing is compared. The check says the design pairs nothing (not "leave
them out"), “Do the conditions differ?” names the design with the Spec's code and what may be
reported (the values per repeat, descriptive only). The exploratory screen runs, as it does
without ``repeat_group`` (owner decision of 12 December 2026): each condition against the control
over the whole table, labelled exploratory, the paired t-test across repeats not run, with the
code. The same tables paired by patient, and without ``repeat_group``, keep their answers."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from morphocoverage import _repeat_groups as rg
from morphocoverage import check_tables
from morphocoverage._unpaired import (
    INFLUENCE_ONE_REPEAT,
    INFLUENCE_UNPAIRED,
    UNPAIRED,
    UNPAIRED_WHY,
)
from morphocoverage.plots_pairwise import DIFFERENT_REPEATS
from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.sampling_unit.reading_text import readings_parts
from morphocoverage.workflows import Setup, _report_steps, html_report, plots, report

CONTROL = {"condition": "ctrl"}
LEAVE_OUT = "add the control to those repeats or leave them out"


def _tables(variant: str, cores: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2 conditions x 3 patients x ``cores`` cores, one image a core; ``variant``: ``paired``
    (each patient holds both conditions), ``unpaired`` (each condition its own patients) or
    ``no_group`` (unpaired, without ``repeat_group``)."""
    rng = np.random.default_rng(0)
    rows = []
    for condition, shift in (("ctrl", 0.0), ("treated", 1.0)):
        for p in range(3):
            patient = f"patient_{p + 1}" if variant == "paired" else f"{condition}_patient_{p + 1}"
            level = rng.normal(5 + shift, 0.3)
            for c in range(cores):
                rows.append(
                    {
                        "condition": condition,
                        "biological_repeat": patient,
                        "technical_repeat": "single",
                        "position_id": f"core_{condition}_{p}_{c}",
                        "repeat_group": patient,
                        "f1": rng.normal(level, 0.2),
                        "f2": rng.normal(2, 0.5),
                    }
                )
    objects = pd.DataFrame(rows)
    if variant == "no_group":
        objects = objects.drop(columns="repeat_group")
    return objects, objects.drop(columns=["f1", "f2"])


def _check(variant: str) -> str:
    objects, fovs = _tables(variant)
    found = check_tables(
        objects, fovs, feature_cols=["f1", "f2"], observation_unit="image", control=CONTROL
    )
    return " ".join(found.summary(detail="full").split())


SETUP = Setup(features=("f1", "f2"), readout="f1", control=CONTROL, observation_unit="image")


@pytest.fixture(scope="module")
def reports() -> dict[str, object]:
    setup = Setup(features=("f1", "f2"), readout="f1", control=CONTROL, observation_unit="image")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {v: report(*_tables(v), setup) for v in ("unpaired", "paired", "no_group")}


def test_the_check_says_an_unpaired_design_pairs_nothing_and_why():
    text = _check("unpaired")
    assert f"The design pairs nothing ({UNPAIRED})" in text
    assert "no repeat holds both a condition and its control" in text
    assert "tests a condition across repeats only against the control of the same biological" in (
        text
    )
    assert (
        "only the exploratory screen can run" in text
        and "The exploratory screen still runs" in (text)
    )
    assert LEAVE_OUT not in text  # wrong advice for this design


def test_the_check_keeps_its_advice_when_only_some_repeats_miss_the_control():
    objects, fovs = _tables("paired")
    # A fourth patient imaged with the treatment only.
    extra = objects[objects["biological_repeat"] == "patient_1"].query("condition == 'treated'")
    extra = extra.assign(biological_repeat="patient_4", repeat_group="patient_4")
    objects = pd.concat([objects, extra], ignore_index=True)
    fovs = objects.drop(columns=["f1", "f2"])
    found = check_tables(
        objects, fovs, feature_cols=["f1", "f2"], observation_unit="image", control=CONTROL
    )
    text = " ".join(found.summary(detail="full").split())
    assert "1 repeat has no control field." in text and LEAVE_OUT in text
    assert UNPAIRED not in text


def test_a_paired_design_gets_no_unpaired_warning():
    text = _check("paired")
    assert UNPAIRED not in text and "no control field" not in text


def test_question_9_screens_an_unpaired_design_and_names_it(reports):
    # Owner decision of 12 December 2026: the exploratory screen runs, labelled exploratory,
    # as without repeat_group; only the paired t-test, which this design cannot run, is not.
    result = reports["unpaired"]
    document = result.document
    headline = document.headlines["conditions"]
    assert not headline.startswith("nothing compared")
    assert "candidates in the exploratory image-level screen" in headline
    assert f"the paired test across repeats was not run: {UNPAIRED_WHY}" in headline
    assert "repeat_group" not in headline  # nothing to declare in this design
    section = " ".join(document.sections["conditions"].split())
    assert f"Exploratory screen only ({UNPAIRED}): " in section
    assert "it describes the observations imaged and is good for finding candidates" in section
    assert "an unpaired design" in section
    assert "the values per biological repeat may be reported, descriptive only" in section
    assert "panel A of the figure of f1 and its table figures/f1_repeats.csv" in section
    # The screen's results carry the code, as the screen of unpaired tables does.
    assert result.settings["repeats_unpaired"] == UNPAIRED
    tests = result.results["discovery"].tests
    assert set(tests["evidence_note"].dropna()) <= {f"t test not assessed: {UNPAIRED}", ""}
    assert "exploratory" in set(tests["evidence_level"])


def test_the_screen_of_an_unpaired_design_matches_the_screen_without_repeat_group(reports):
    # The same tables, read the same way: each condition against the control, whole table.
    # Every number and flag is the same, not only the direction (#732); only the note, which
    # says why no paired test was run, names another reason.
    unpaired = reports["unpaired"].results["discovery"].tests
    absent = reports["no_group"].results["discovery"].tests
    assert len(unpaired) == 2
    note = "evidence_note"
    pd.testing.assert_frame_equal(
        unpaired.drop(columns=note), absent.drop(columns=note), check_exact=True
    )
    assert not unpaired[note].equals(absent[note])


def test_the_screen_reads_repeat_groups_named_otherwise_than_their_folders(reports):
    # A folder's name is not its repeat group's (#732): the screen gives the same numbers.
    objects, fovs = _tables("unpaired")
    named = {name: f"group_{i}" for i, name in enumerate(sorted(set(fovs["biological_repeat"])))}
    tables = [t.assign(repeat_group=t["biological_repeat"].map(named)) for t in (objects, fovs)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        renamed = report(*tables, SETUP).results["discovery"].tests
    pd.testing.assert_frame_equal(
        renamed, reports["unpaired"].results["discovery"].tests, check_exact=True
    )


def test_the_page_plan_never_asks_to_declare_repeat_groups_for_an_unpaired_design(
    reports, tmp_path
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        page = html_report(reports["unpaired"], *_tables("unpaired"), tmp_path)
    text = page.read_text()
    assert "Declare which folders are one biological repeat" not in text
    assert f"({UNPAIRED}, an unpaired design)" in text
    assert "compared with it over the whole table" in text


def test_the_paired_contrast_alone_says_no_cross_repeat_d_is_given():
    # Where the screen does not run (the paired contrast read alone), “Do the conditions differ?”
    # paragraph names the design and says no d between conditions of different repeats is given.
    objects, fovs = _tables("unpaired")
    contrast = condition_contrast(
        objects, fovs, feature="f1", control=CONTROL, observation_unit="image"
    )
    text = " ".join(" ".join(readings_parts(contrast)).split())
    assert f"Unpaired design ({UNPAIRED})" in text
    assert "No Cohen's d between conditions imaged in different biological repeats is given" in (
        text
    )
    assert "is not a comparison" in text
    assert "marked †" not in text and "f1_pairs.csv" not in text


@pytest.mark.parametrize("variant", ["paired", "no_group"])
def test_question_9_is_unchanged_where_something_is_compared(reports, variant):
    document = reports[variant].document
    assert not document.headlines["conditions"].startswith("nothing compared")
    assert UNPAIRED not in document.sections["conditions"]
    # The exploratory screen still runs without repeat_group (its behaviour is unchanged).
    if variant == "no_group":
        assert "exploratory image-level screen" in document.headlines["conditions"]


def test_question_6_reads_the_field_weighted_mean_when_the_screen_runs(reports):
    # The screen compares over the whole table, as without repeat_group: no result across
    # repeats to sway, so influence is judged on each group's field-weighted mean, never
    # said to be on a paired result.
    for variant in ("unpaired", "no_group"):
        inspection = reports[variant].results["inspection"]
        assert inspection.settings.get("influence_on") != "result"
        assert "skipped_unpaired" not in inspection.settings
    assert INFLUENCE_UNPAIRED not in reports["unpaired"].document.headlines["inspect"]
    unpaired = reports["unpaired"].document.headlines["inspect"]
    assert unpaired == reports["no_group"].document.headlines["inspect"]


def test_question_6_still_checks_influence_when_the_repeats_are_paired():
    # 4 cores (fields) a group, the least a group needs to be weighed: influence is checked.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paired = report(*_tables("paired", cores=4), SETUP)
    inspection = paired.results["inspection"]
    assert "influence" in inspection.settings["checked"]
    assert inspection.settings["skipped_unpaired"] == []
    assert inspection.settings["skipped_small"] == []
    assert INFLUENCE_UNPAIRED not in paired.document.headlines["inspect"]


def test_question_6_says_influence_was_not_checked_when_paired_groups_have_3_cores(reports):
    # Paired, but 3 cores (fields) a group: no group can be weighed, so influence is not
    # checked and the report says so (owner decision 13, 15 December 2026, #725).
    result = reports["paired"]
    inspection = result.results["inspection"]
    assert "influence" not in inspection.settings["checked"]
    assert inspection.settings["skipped_unpaired"] == []
    assert len(inspection.settings["skipped_small"]) == 6
    headline = result.document.headlines["inspect"]
    assert "influence not checked: no group could be tested by leaving one field out" in headline
    assert INFLUENCE_UNPAIRED not in headline
    assert "(influence" not in inspection.summary()


def _pairs(objects: pd.DataFrame, fovs: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return plots(objects, fovs, SETUP)["f1"][0].pairwise


def test_nothing_paired_leaves_the_cross_repeat_d_out_of_panel_b_and_the_pairs_table(
    reports, tmp_path
):
    # Owner, 2026-12-12: the d between different patients is dropped, not shown with a †.
    assert _pairs(*_tables("unpaired")).empty
    paired = _pairs(*_tables("paired"))
    assert list(paired["status"]) == ["ok"] and int(paired["shared_repeats"].iloc[0]) == 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        html_report(reports["unpaired"], *_tables("unpaired"), tmp_path)
    figures = tmp_path / "figures"
    assert (figures / "f1_repeats.csv").exists()  # panel A's values stay
    assert not list(figures.glob("*_pairs.csv"))  # no pair left to write
    page = (tmp_path / "report.html").read_text()
    assert 'class="pl-pair"' not in page and "Pairs (CSV)" not in page


def test_partly_paired_repeats_keep_the_cross_repeat_d_marked():
    # ctrl and drugA share patients 1-3; drugB has its own patients: its d against ctrl
    # stays, described as imaged in different repeats (marked † in panel C).
    objects, _ = _tables("paired")
    other = objects[objects["condition"] == "treated"].assign(
        condition="drugB",
        biological_repeat=lambda t: "b_" + t["biological_repeat"],
        repeat_group=lambda t: "b_" + t["repeat_group"],
        position_id=lambda t: "b_" + t["position_id"],
    )
    objects = pd.concat([objects, other], ignore_index=True)
    pairs = _pairs(objects, objects.drop(columns=["f1", "f2"])).set_index(["first", "second"])
    apart = pairs.loc[("ctrl", "drugB")]
    assert apart["status"] == DIFFERENT_REPEATS and np.isfinite(apart["d"])
    assert pairs.loc[("ctrl", "treated"), "status"] == "ok"


def test_question_6_says_influence_was_not_assessed_with_one_paired_repeat():
    # One biological repeat holds both conditions (n = 1): no result across repeats to sway.
    rng = np.random.default_rng(1)
    rows = [
        {
            "condition": condition,
            "biological_repeat": "patient_1",
            "repeat_group": "patient_1",
            "position_id": f"{condition}_{field}",
            "f1": value,
            "f2": rng.normal(2, 0.5),
        }
        for condition, level in (("ctrl", 5.0), ("treated", 6.0))
        for field in range(5)
        for value in rng.normal(level, 0.2, 4)
    ]
    objects = pd.DataFrame(rows)
    fovs = objects.drop(columns=["f1", "f2"]).drop_duplicates("position_id")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, SETUP)
    settings = result.results["inspection"].settings
    assert "influence" not in settings["checked"]
    assert len(settings["skipped_one_repeat"]) == 2 and settings["skipped_unpaired"] == []
    headline = result.document.headlines["inspect"]
    assert INFLUENCE_ONE_REPEAT in headline and INFLUENCE_UNPAIRED not in headline
    section = " ".join(result.document.sections["inspect"].split())
    assert "influence, count checked" not in section
    assert "only one biological repeat holds both a condition and its control" in section


@pytest.mark.parametrize("variant", ["unpaired", "no_group", "paired"])
def test_question_2_says_the_exploratory_screen_only_on_the_screen_paths(reports, variant):
    # Both screen paths (an unpaired design with a valid repeat_group, and no repeat_group)
    # compare over the whole table and say it is the exploratory screen; the paired design
    # compares within single repeats and never says it.
    headline = reports[variant].document.headlines["enough"]
    short = " ".join(reports[variant].summary().split())
    screen = "over the whole table (the exploratory screen)"
    if variant == "paired":
        assert "(the exploratory screen)" not in headline
        assert "within single repeats" in headline
        assert "(the exploratory screen)" not in short
    else:
        assert screen in headline
        assert f"Did I image enough? — to compare with the control, {screen}" in short


@pytest.mark.parametrize("held_in", ["observations", "fovs", "both"])
def test_an_unpaired_design_holding_the_screens_column_is_refused_by_check_and_report(
    monkeypatch, held_in
):
    """Guards against the check accepting a valid ``repeat_group`` that pairs nothing while
    the tables hold ``repeat_folder``, then the report computing the paired contrast and
    failing in the exploratory screen with a bare ``ValueError``: the check and the report
    refuse it alike, by code, before the conditions are compared."""
    objects, fovs = _tables("unpaired")
    held = {"repeat_folder": "x"}
    if held_in in ("observations", "both"):
        objects = objects.assign(**held)
    if held_in in ("fovs", "both"):
        fovs = fovs.assign(**held)
    check = check_tables(
        objects, fovs, feature_cols=["f1", "f2"], observation_unit="image", control=CONTROL
    )
    assert not check.ok and [e for e in check.errors if f"({rg.SCREEN_COLUMN})" in e.title]

    def compared(*args, **kwargs):
        raise AssertionError("the conditions were compared before the refusal")

    monkeypatch.setattr(_report_steps, "conditions", compared)
    with pytest.raises(rg.PairingRefused) as refused, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report(objects, fovs, SETUP)
    assert refused.value.code == rg.SCREEN_COLUMN


def test_a_paired_design_or_one_without_a_control_holding_the_column_still_runs():
    """The column is refused only where the screen reads it: a paired design, and a report
    comparing no conditions, run with it."""
    held = {"repeat_folder": "x"}
    objects, fovs = _tables("paired")
    assert check_tables(
        objects.assign(**held),
        fovs.assign(**held),
        feature_cols=["f1", "f2"],
        observation_unit="image",
        control=CONTROL,
    ).ok
    objects, fovs = _tables("unpaired")
    no_control = Setup(features=("f1", "f2"), readout="f1", observation_unit="image")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert report(objects.assign(**held), fovs.assign(**held), no_control) is not None


def _several_controls(paired_t3: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``c1`` the control of ``t1``, ``c2`` of ``t2`` and ``t3``, each condition from its own
    3 patients (``paired_t3``: ``t3`` imaged in ``c2``'s patients instead)."""
    rng = np.random.default_rng(0)
    rows = []
    for condition in ("c1", "c2", "t1", "t2", "t3"):
        for p in range(3):
            source = "c2" if paired_t3 and condition == "t3" else condition
            patient = f"{source}_patient_{p}"
            for field in range(3):
                rows += [
                    {
                        "condition": condition,
                        "biological_repeat": patient,
                        "repeat_group": patient,
                        "technical_repeat": "single",
                        "position_id": f"{condition}_{p}_{field}",
                        "f1": value,
                    }
                    for value in rng.normal(5, 0.3, 4)
                ]
    objects = pd.DataFrame(rows)
    return objects, objects.drop(columns="f1").drop_duplicates("position_id")


SEVERAL = Setup(
    features=("f1",),
    readout="f1",
    control={"condition": {"c1": {"t1": "t1"}, "c2": {"t2": "t2", "t3": "t3"}}},
    master_control="c1",
    observation_unit="image",
)


@pytest.mark.parametrize("max_conditions", [3, 12], ids=["split", "one figure"])
def test_a_split_figure_of_an_unpaired_design_shows_no_cross_repeat_d(max_conditions):
    """Guards against a part of a split figure that shows no condition beside its own control
    (c1 leading t2 and t3, whose control c2 is in another part) keeping the d between
    different patients: the declared design pairs nothing, so no part keeps such a pair, and
    a part left without pairs has no panels B and C."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = plots(*_several_controls(), SEVERAL, max_conditions=max_conditions)["f1"]
    assert len(parts) == (2 if max_conditions == 3 else 1)
    for part in parts:
        assert part.pairwise.empty or DIFFERENT_REPEATS not in set(part.pairwise["status"])


def test_a_partly_paired_design_of_several_controls_keeps_its_cross_repeat_d():
    # t3 shares c2's patients: the design pairs something, so the d between different
    # patients stays where shown, marked as before.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = plots(*_several_controls(paired_t3=True), SEVERAL, max_conditions=12)["f1"]
    pairs = parts[0].pairwise.set_index(["first", "second"])
    assert DIFFERENT_REPEATS in set(pairs["status"])
    assert pairs.loc[("c2", "t3"), "status"] == "ok"


def test_several_controls_that_pair_nothing_refuse_the_screens_column_up_front(monkeypatch):
    """Guards against a design of several own controls that pairs nothing, holding
    ``repeat_folder``, refused only inside the exploratory screen after the conditions were
    compared: the report refuses it before computing, and the check (on the controls'
    pool, as the entry checks them) refuses it alike."""
    objects, fovs = _several_controls()
    held = {"repeat_folder": "x"}
    check = check_tables(
        objects.assign(**held),
        fovs.assign(**held),
        feature_cols=["f1"],
        observation_unit="image",
        control={"condition": ("c1", "c2")},
    )
    assert not check.ok and [e for e in check.errors if f"({rg.SCREEN_COLUMN})" in e.title]

    def compared(*args, **kwargs):
        raise AssertionError("the conditions were compared before the refusal")

    monkeypatch.setattr(_report_steps, "conditions", compared)
    with pytest.raises(rg.PairingRefused) as refused, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report(objects.assign(**held), fovs.assign(**held), SEVERAL)
    assert refused.value.code == rg.SCREEN_COLUMN
    with pytest.raises(rg.PairingRefused) as refused, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plots(objects.assign(**held), fovs.assign(**held), SEVERAL)
    assert refused.value.code == rg.SCREEN_COLUMN
    paired_objects, paired_fovs = _several_controls(paired_t3=True)  # pairs t3 and c2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = plots(paired_objects.assign(**held), paired_fovs.assign(**held), SEVERAL)
    assert found["f1"]
