"""The report as a cell biologist reads it (owner decisions of 2026-10-01, after a reading of
the four lab reports by a biologist): the verdict says "reproducible across repeats", the
markers say what was found, the advice names each condition's repeats, the correction
family is counted, and a figure-legend paragraph gives n, the test, the adjusted p and the
change."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from morphocoverage._style import Status
from morphocoverage.sampling_unit.contrast import condition_contrast
from morphocoverage.sampling_unit.discovery import feature_discovery
from morphocoverage.workflows._html_plan import _difference_goal
from morphocoverage.workflows._html_render import chip
from morphocoverage.workflows._html_sections import what_checked
from morphocoverage.workflows._html_tests import figure_legends
from morphocoverage.workflows.setup import Setup

LAB = Path(__file__).resolve().parents[1] / "data" / "lab"
sys.path.insert(0, str(LAB))
import catalog


@pytest.fixture(scope="module")
def glioma():
    data = catalog.load("cct7_cct8_glioma_cdm_tracks")
    contrast = condition_contrast(
        *data.tables, feature="Mean Speed", control=data.control, observation_unit="track"
    )
    return data, contrast


def test_the_plan_names_the_repeats_each_condition_needs(glioma):
    """CCT8 needs about 5 repeats, CCT7 more than 30: one number for all four was wrong. The
    plan of the next experiment gives them condition by condition."""
    _, contrast = glioma
    result = SimpleNamespace(
        setup=SimpleNamespace(readout="Mean Speed", columns=("Mean Speed",)),
        discovery=None,
        results={"contrast": contrast},
    )
    _, panel = _difference_goal(result)
    cells = r"<tr><td>Mean Speed</td><td>(.*?)</td><td>.*?</td><td>(.*?)</td>"
    rows = dict(re.findall(cells, panel))
    assert rows["siCCT8#5"] == rows["siCCT8#8"] == "5"
    assert rows["siCCT7#3"] == rows["siCCT7#6"] == "more than 30"


def test_the_correction_family_is_counted_per_sub_experiment(glioma):
    data, _ = glioma
    discovery = feature_discovery(
        *data.tables,
        features=list(data.feature_cols),
        control=data.control,
        n_permutations=99,
        observation_unit="track",
    )
    text = " ".join(discovery.summary().split())
    assert "Benjamini-Hochberg within each sub-experiment: 26 tests in each of 2" in text


def _legends(contrast, readout, unit):
    """The page's figure legends for a one-feature report of ``contrast``."""
    result = SimpleNamespace(
        discovery=None,
        results={"contrast": contrast},
        setup=Setup(readout=readout, observation_unit=unit),
    )
    return figure_legends(result)


def test_the_legend_gives_n_the_test_the_family_and_the_change(glioma):
    _, contrast = glioma
    box = _legends(contrast, "Mean Speed", "tracks")["Mean Speed"]
    # n is the tracks shown, given per condition when the conditions are not compared in the
    # same repeats (owner, 2026-10-02); the control counted in the 6 repeats it pairs with.
    assert box.startswith(
        "n = 590 tracks shown. siCCT7#3: n = 92 tracks from 3 repeats, at least 28 per repeat; "
    )
    assert "siCTRL: n = 184 tracks from 6 repeats, at least 22 per repeat. Paired t-test" in box
    assert "per sub-experiment" not in box and "one well" not in box
    assert "within each sub-experiment (2 tests in each of 2 sub-experiments" in box
    # The numbers of the table across repeats: the change, the mean d, adjusted p and p.
    assert "siCCT8#5: change ×0.65, d -1.06, adjusted p 0.0506 (p 0.0494)" in box
    assert "adjusted p ≤ 0.05" in box and " q " not in box


def test_one_repeat_gets_a_descriptive_legend_and_no_test():
    data = catalog.load("cct8_cdm_morphology")
    objects, fovs = data.tables
    one = condition_contrast(
        objects[objects["biological_repeat"] == "1"],
        fovs[fovs["biological_repeat"] == "1"],
        feature="Area",
        control=data.control,
        observation_unit="cell",
    )
    box = _legends(one, "Area", "cells")["Area"]
    assert box.startswith(
        "n = 70 cells shown, from 1 biological repeat, at least 18 per condition; no test "
        "across repeats (it needs 3)."
    )
    assert "Described as one experiment: " in box
    assert "siCCT8#5: change ×0.82, d -0.48" in box


def test_the_markers_say_what_was_found():
    assert "Not yet" in chip(Status.CAUTION, "enough", "to compare ...: shown in 0 of 1 comparison")
    assert "Partly" in chip(Status.CAUTION, "enough", "shown in 2 of 6 comparisons")
    assert "Enough" in chip(Status.OK, "enough", "shown in 2 of 2 comparisons")
    # No rule met is no fault of the data: the page said "Check the data first" on clean data.
    for before in ("", "small-state representation not assessed; "):
        unmet = chip(Status.CAUTION, "enough", f"{before}no rule met in any of the 2 wells")
        assert "Not yet" in unmet and "Check the data" not in unmet
    dirty = "2 fields are copies; no rule met in any of the 2 wells"
    assert "Check the data first" in chip(Status.PROBLEM, "enough", dirty)
    assert "No conclusion (n = 1)" in chip(
        Status.NOT_ASSESSED, "conditions", "x, 1 condition in one biological repeat (n = 1, so"
    )
    assert "Differs" in chip(Status.OK, "conditions", "reproducible across repeats: a")
    trend = "Area, ...: same direction in every repeat, not significant: a (lower)"
    assert "Trend only" in chip(Status.CAUTION, "conditions", trend)
    assert "Nothing flagged" in chip(Status.OK, "inspect", "no field stands out")


def test_a_rule_that_does_not_apply_is_not_listed_as_checked():
    setup = Setup(readout="x", features=("x",), observation_unit="track")
    lines = what_checked(setup, ["mean-precision rule, per track, 5%"])
    checked = next(line for line in lines if line.startswith("Stopping rules checked"))
    assert "per track" not in checked
    assert any(line.startswith("Not applicable to tracks: mean-precision rule") for line in lines)


def test_any_feature_significant_across_repeats_answers_yes():
    """CDM: Round, AR, Major and Feret are reproducible across repeats: the conditions differ.
    The report is neutral: Area, the readout optimise and live target, is not singled out."""
    from morphocoverage.retrospective.report_status import conditions_status
    from morphocoverage.sampling_unit.discovery import feature_discovery

    data = catalog.load("cct8_cdm_morphology")
    contrast = condition_contrast(
        *data.tables, feature="Area", control=data.control, observation_unit="cell"
    )
    discovery = feature_discovery(
        *data.tables,
        features=list(data.feature_cols),
        control=data.control,
        n_permutations=99,
        observation_unit="cell",
    )
    status, headline = conditions_status(contrast, None, discovery)
    assert status is Status.OK
    assert headline.startswith(
        "4 of 10 features reproducible across repeats (Round, AR, Major and Feret)"
    )
    # Neutral: no feature is singled out as the readout.
    assert "Area" not in headline
    # Without the other features, the readout alone is a trend.
    assert conditions_status(contrast, None)[0] is Status.CAUTION


def test_a_caution_in_the_section_does_not_turn_differs_into_a_caution():
    """Through the whole report: CDM's conditions section holds ⚠️ lines (candidates that go
    different ways between repeats), and its answer is still ✅, the features significant."""
    import warnings

    import run_lab

    from morphocoverage.workflows import report

    data = catalog.load("cct8_cdm_morphology")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(*data.tables, run_lab.setup_for(data))
    status = result.document.statuses["conditions"]
    headline = result.document.headlines["conditions"]
    assert status is Status.OK and headline.startswith("4 of 10 features reproducible")
    assert "⚠️" in result.document.short["conditions"]


def test_fields_to_inspect_only_where_a_field_is_named():
    judged = "no field stands out; some reasons not judged in some groups"
    assert "Partly checked" in chip(Status.CAUTION, "inspect", judged)
    named = f"{judged}; integrity names 2 fields"
    assert "Fields to inspect" in chip(Status.CAUTION, "inspect", named)
    assert "Fields to inspect" in chip(Status.CAUTION, "inspect", "3 fields to look at")
