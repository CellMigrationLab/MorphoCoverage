"""An unpaired design: no biological repeat holds both a condition and its control.

Two conditions from different patients, each patient a biological repeat with 3 cores (the
fields), a valid ``repeat_group``: MorphoCoverage tests a condition only against the control
of the same repeat, so nothing is compared. The check says the design pairs nothing (not "leave
them out"), question 9 names the design with the Spec's code and what may be reported (the
values per repeat, descriptive only), and question 6 never calls the influence on the result
checked (there is no result to sway). The same tables paired by patient, and without
``repeat_group``, keep their answers.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from morphocoverage import check_tables
from morphocoverage._style import Status
from morphocoverage._unpaired import (
    INFLUENCE_ONE_REPEAT,
    INFLUENCE_UNPAIRED,
    NOTHING_COMPARED,
    UNPAIRED,
)
from morphocoverage.plots_pairwise import DIFFERENT_REPEATS
from morphocoverage.workflows import Setup, html_report, plots, report

CONTROL = {"condition": "ctrl"}
LEAVE_OUT = "add the control to those repeats or leave them out"


def _tables(variant: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2 conditions x 3 patients x 3 cores, one image a core; ``variant``: ``paired`` (each
    patient holds both conditions), ``unpaired`` (each condition its own patients) or
    ``no_group`` (unpaired, without ``repeat_group``)."""
    rng = np.random.default_rng(0)
    rows = []
    for condition, shift in (("ctrl", 0.0), ("treated", 1.0)):
        for p in range(3):
            patient = f"patient_{p + 1}" if variant == "paired" else f"{condition}_patient_{p + 1}"
            level = rng.normal(5 + shift, 0.3)
            for c in range(3):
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
    assert "tests a condition only against the control of the same biological repeat" in text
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


def test_question_9_names_the_unpaired_design_and_what_may_be_reported(reports):
    document = reports["unpaired"].document
    assert document.statuses["conditions"] is Status.NOT_ASSESSED
    headline = document.headlines["conditions"]
    assert headline == NOTHING_COMPARED
    assert headline.startswith("nothing compared: no biological repeat holds both")
    assert UNPAIRED in headline and "descriptive only" in headline
    section = " ".join(document.sections["conditions"].split())
    assert f"Unpaired design ({UNPAIRED})" in section
    assert "values per biological repeat, descriptive only" in section
    assert "panel A of the figure of f1 and its table figures/f1_repeats.csv" in section
    # The d between different patients is not shown, and the section says so and why.
    assert "No Cohen's d between conditions imaged in different biological repeats is given" in (
        section
    )
    assert "is not a comparison" in section
    assert "marked †" not in section and "f1_pairs.csv" not in section


@pytest.mark.parametrize("variant", ["paired", "no_group"])
def test_question_9_is_unchanged_where_something_is_compared(reports, variant):
    document = reports[variant].document
    assert not document.headlines["conditions"].startswith("nothing compared")
    assert UNPAIRED not in document.sections["conditions"]
    # The exploratory screen still runs without repeat_group (its behaviour is unchanged).
    if variant == "no_group":
        assert "exploratory image-level screen" in document.headlines["conditions"]


def test_question_6_says_influence_was_not_assessed_when_nothing_is_paired(reports):
    inspection = reports["unpaired"].results["inspection"]
    assert "influence" not in inspection.settings["checked"]
    assert len(inspection.settings["skipped_unpaired"]) == 6
    document = reports["unpaired"].document
    status, headline = document.statuses["inspect"], document.headlines["inspect"]
    assert status is not Status.OK
    assert INFLUENCE_UNPAIRED in headline
    section = " ".join(document.sections["inspect"].split())
    assert "(influence, count checked)" not in section
    assert "Influence on the result not judged in treated · repeat treated_patient_3" in section


def test_question_6_still_checks_influence_when_the_repeats_are_paired(reports):
    inspection = reports["paired"].results["inspection"]
    assert "influence" in inspection.settings["checked"]
    assert inspection.settings["skipped_unpaired"] == []
    assert INFLUENCE_UNPAIRED not in reports["paired"].document.headlines["inspect"]


def test_a_negative_value_does_not_make_an_unpaired_influence_checked():
    # One group skipped for a negative value used to count as compared, so question 6 said
    # "(influence, count checked)" on a design that pairs nothing.
    objects, fovs = _tables("unpaired")
    objects.loc[objects.index[0], "f1"] = -1.0
    setup = Setup(features=("f1", "f2"), readout="f1", control=CONTROL, observation_unit="image")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(objects, fovs, setup)
    settings = result.results["inspection"].settings
    assert "influence" not in settings["checked"]
    assert len(settings["skipped_unpaired"]) == 5 and len(settings["skipped_summaries"]) == 1
    assert INFLUENCE_UNPAIRED in result.document.headlines["inspect"]
    assert "influence, count checked" not in result.document.sections["inspect"]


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
    # stays, described as imaged in different repeats (marked † in panel B).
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
