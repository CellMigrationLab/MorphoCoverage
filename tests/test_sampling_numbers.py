"""Numbers and texts the owner decided on 26 December 2026: unequal sides, how precise a mean is
now, the median beside the mean, the repeats for all features, and answers that agree."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage._style import Status
from morphocoverage.retrospective import microscopist_report
from morphocoverage.sampling_unit import condition_contrast
from morphocoverage.sampling_unit._cell_chance import (
    _chance_columns,
    chance_without_effect,
    equal_sides,
)
from morphocoverage.sampling_unit.contrast_sampling import noncentral_d_interval, projected_fields
from morphocoverage.sampling_unit.discovery import feature_discovery
from morphocoverage.sampling_unit.repeat_plan import repeats_needed, with_all_features
from morphocoverage.workflows import Setup, report
from morphocoverage.workflows._before_compare import (
    OUTLINES,
    Findings,
    findings_card,
    findings_text,
    with_findings,
)
from morphocoverage.workflows._html_plan_repeats import _plan_table
from morphocoverage.workflows._precision_now import fields_in_all, now_line, precision_now
from morphocoverage.workflows._results import Report


def test_unequal_sides_count_as_the_equal_ones_that_compare_as_precisely():
    assert equal_sides(27, 18) == pytest.approx(21.6)
    assert equal_sides(30, 30) == 30 and equal_sides(0, 5) == 0
    d, n1, n2 = 0.41, 20, 40
    low, high = noncentral_d_interval(d, n1, n2)
    needed = projected_fields(equal_sides(n1, n2), d, low, high)[0]
    # At that many a side the interval is about as wide as d: shown in 1 of 2.
    ends = noncentral_d_interval(d, round(needed), round(needed))
    assert (ends[1] - ends[0]) / 2 == pytest.approx(d, rel=0.03)


def test_the_contrast_projects_from_both_sides():
    """One value per field, 20 against 60: before, the projection started from 20."""
    rng = np.random.default_rng(5)
    rows = [
        {
            "condition": c,
            "biological_repeat": "r",
            "repeat_group": "r",
            "image_file": f"{c}{i}",
            "label_id": 1,
            "x": v,
        }
        for c, n, shift in (("ctrl", 60, 0.0), ("kd", 20, 0.35))
        for i, v in enumerate(10 + shift + stats_like(rng, n))
    ]
    objects = pd.DataFrame(rows)
    fovs = objects[["condition", "biological_repeat", "repeat_group", "image_file"]]
    table = condition_contrast(
        objects, fovs, feature="x", control={"condition": "ctrl"}, observation_unit="cell"
    ).table
    row = table.iloc[0]
    asked = projected_fields(30, row["d_objects"], row["d_low"], row["d_high"])[0]
    assert row["fields_to_resolve"] == np.ceil(asked)


def stats_like(rng: np.random.Generator, n: int) -> np.ndarray:
    """``n`` values of mean 0 and SD 1 exactly, so the d is the shift."""
    values = rng.normal(size=n)
    return (values - values.mean()) / values.std(ddof=1)


def test_the_chance_without_an_effect_with_unequal_sides_is_the_simulated_one():
    row = _chance_columns({"r": 844}, {"r": 3913}, 0.25, np.nan, 0, 0)
    rng = np.random.default_rng(0)
    apart = rng.normal(0, 0.25, 40000) + rng.normal(0, np.sqrt(1 / 844 + 1 / 3913), 40000)
    seen = float((np.abs(apart) > 1.96 * np.sqrt(1 / 844 + 1 / 3913)).mean())
    assert row["chance_low"] == pytest.approx(seen, abs=0.01)
    assert chance_without_effect((844 + 3913) / 2, 0.25) > seen + 0.04  # the average, before


def test_the_fields_needed_in_all_follow_the_rules_own_limit():
    # Two public tissue sets, 7 images each: 4.8% and 8.7% of the mean now, a rule at 5%.
    assert fields_in_all(0.048, 7, 0.05) == 16
    assert fields_in_all(0.087, 7, 0.05) == 37
    assert fields_in_all(0.001, 7, 0.05) == 6  # never fewer than the rule judges
    assert fields_in_all(3.0, 7, 0.05) == np.inf


def test_fields_without_cells_do_not_count_as_information_about_the_mean():
    """6 fields with cells, alone and among 20: the same error, and the rule needs 38 fields with
    cells either way; before, 101 fields in all were given, of which only 30 would hold any."""
    fields = [f"i{k}" for k in range(20)]
    cells = zip(fields[::4] + fields[-1:], (7, 8, 9, 11, 12, 13), strict=True)
    objects = pd.DataFrame(
        [
            {"image_file": f, "label_id": j, "x": v + e}
            for f, v in cells
            for j, e in enumerate((-1, 1))
        ]
    ).assign(condition="c", biological_repeat="r")
    fovs = pd.DataFrame({"image_file": fields, "condition": "c", "biological_repeat": "r"})
    now = precision_now(objects, fovs, Setup(readout="x", observation_unit="cell"), ["x"])
    assert now[["fields", "needs"]].iloc[0].tolist() == [20, 127]
    assert fields_in_all(0.0966, 6, 0.05) == 38
    assert fields_in_all(0.0966, 20, 0.05, 6) == np.ceil(38 * 20 / 6)


def _now(**columns):
    now = pd.DataFrame({"feature": "area", "target": 0.05, "unit": "cells", **columns})
    return now if "filled" in now else now.assign(filled=now["fields"])


def test_how_precise_the_mean_is_now_is_said_with_the_fields_in_all():
    one = now_line(_now(fields=[7], error=[0.048], needs=[16.0]), "area", "well", "images")
    assert one == (
        "The standard error of the mean is now 4.8% of the mean, with 7 images. The rule asks "
        "more: that the upper limit of this error, not the error itself, be at most 5%. If further "
        "images vary as these do, the rule needs about 16 images in all: a guide."
    )
    wells = _now(fields=[7, 9], error=[0.012, 0.087], needs=[np.nan, 37.0])
    said = now_line(wells, "area", "well", "fields")
    assert "each well’s mean is now 1.2% to 8.7% of the mean, with 7 to 9 fields per well" in said
    assert "about 40 fields per well in all in the 1 well not there yet" in said
    assert "upper limit" not in said  # the well below 5% meets the rule
    met = now_line(_now(fields=[7], error=[0.01], needs=[np.nan]), "area", "well", "fields")
    assert met.endswith("with 7 fields.")
    assert now_line(None, "area", "well", "fields") == ""


def _wells(*filled):
    """One well per entry of ``filled``, of 6 images, that many of them with cells."""
    centres = (8, 12, 9, 13, 7, 11)
    objects = [
        {"image_file": f"{w}{i}", "condition": f"w{w}", "label_id": j, "x": centres[i] + e}
        for w, n in enumerate(filled)
        for i in range(n)
        for j, e in enumerate((-1, 1))
    ]
    fovs = [
        {"image_file": f"{w}{i}", "condition": f"w{w}"}
        for w in range(len(filled))
        for i in range(6)
    ]
    tables = [pd.DataFrame(t).assign(biological_repeat="r") for t in (objects, fovs)]
    now = precision_now(*tables, Setup(readout="x", observation_unit="cell"), ["x"])
    return now, now_line(now, "x", "well", "images")


@pytest.mark.parametrize("filled", [2, 4, 5])
def test_the_images_needed_in_all_are_given_from_five_images_with_cells(filled):
    """Owner, 27 December 2026: from 2 images the number is often half the real need or less."""
    now, said = _wells(filled)
    assert np.isfinite(now["error"].iloc[0]) and now["filled"].iloc[0] == filled
    assert said.startswith("The standard error of the mean is now ")
    without = (
        " The number of images the rule needs in all is not given: from fewer than 5 images "
        "with cells it is often far too low."
    )
    assert said.endswith(without) == (filled < 5) == np.isnan(now["needs"].iloc[0])
    assert ("in all: a guide." in said) == (filled == 5)


def test_the_wells_without_a_number_are_counted():
    now, said = _wells(6, 5, 4, 1)
    assert now["needs"].notna().tolist() == [True, True, False, False]
    assert "with 6 images per well, in 3 of 4 wells." in said
    assert " images per well in all in 2 wells: a guide." in said
    assert said.endswith(
        " For 2 wells the number of images the rule needs in all is not given: from fewer than 5 "
        "images with cells it is often far too low; 1 of them without a standard error either."
    )
    assert (
        " For 1 well the number of images the rule needs in all is not given: from"
        in _wells(6, 4)[1]
    )
    alone = _wells(6, 1)[1]
    assert alone.endswith(
        " For 1 well the number of images the rule needs in all is not given: no standard error "
        "can be estimated."
    )
    assert "For 2 wells the number" in _wells(4, 3)[1] and "a guide" not in _wells(4, 3)[1]
    assert _wells(1)[1] == ""  # no error either: the rule's own line says what is missing


def test_no_well_is_said_to_lack_a_number_when_every_well_has_one():
    now, said = _wells(6, 5)
    assert now["needs"].notna().all()
    assert said.endswith(" images per well in all: a guide.") and "not given" not in said


def test_one_value_per_image_is_not_said_to_be_images_with_images():
    now = _now(fields=[3], error=[0.08], needs=[np.nan], unit="images")
    assert "from fewer than 5 fields it is" in now_line(now, "area", "well", "fields")


@pytest.fixture(scope="module")
def tissue():
    """One condition, 7 images of one value each."""
    values = 10 + 1.3 * stats_like(np.random.default_rng(2), 7)
    objects = pd.DataFrame({"image_file": [f"i{k}" for k in range(7)], "label_id": 1, "x": values})
    objects = objects.assign(condition="tissue", biological_repeat="r")
    fovs = objects[["condition", "biological_repeat", "image_file"]]
    return report(objects, fovs, Setup(readout="x", observation_unit="image"))


def test_the_report_says_how_many_images_are_needed_in_all(tissue):
    for text in (tissue.document.short["enough"], tissue.document.sections["enough"]):
        flat = " ".join(text.split())
        assert "the standard error of the mean is now 4.9% of the mean" in flat
        assert "in all: a guide" in flat


def test_the_whole_fields_are_compared_by_their_error_not_their_variance():
    rng = np.random.default_rng(3)
    field = np.repeat(rng.normal(0, 1, 12), 10)
    objects = pd.DataFrame({"image_file": np.repeat([f"f{i}" for i in range(12)], 10)})
    objects = objects.assign(label_id=range(120), condition="a", biological_repeat="r")
    objects["x"] = 20 + field + rng.normal(0, 1, 120)
    fovs = objects[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    result = report(objects, fovs, Setup(readout="x", observation_unit="cell"))
    effect = result.results["variability"].groups["design_effect"].iloc[0]
    said = " ".join(result.document.headlines["unit"].split())
    assert f"the error of a mean from whole fields is {effect**0.5:.1f}x that from" in said
    # “What limits my sampling?” says the same number, not the variance's.
    assert f"whole fields is {effect**0.5:.1f}x that from" in result.document.headlines["profile"]


def test_the_median_stands_beside_the_mean():
    """A few very bright cells double the mean of the drug; the typical cell is unchanged."""
    rng = np.random.default_rng(4)
    rows = []
    for repeat in ("r1", "r2", "r3"):
        for condition in ("ctrl", "drug"):
            values = np.exp(rng.normal(0, 0.1, 200)) * 10
            values[: 10 if condition == "drug" else 0] *= 25
            for i, value in enumerate(values):
                name = f"{repeat}{condition}{i % 5}"
                rows.append((condition, repeat, repeat, name, i, value, rng.normal(5, 1)))
    names = ["condition", "biological_repeat", "repeat_group", "image_file", "label_id", "x", "y"]
    objects = pd.DataFrame(rows, columns=names)
    fovs = objects[names[:4]].drop_duplicates()
    found = feature_discovery(
        objects,
        fovs,
        features=["x", "y"],
        control={"condition": "ctrl"},
        observation_unit="cell",
        n_permutations=99,
    )
    row = found.tests.set_index("feature").loc["x"]
    assert row["change"] > 2 and row["median_change"] == pytest.approx(1, abs=0.05)
    assert "of the median" in found.summary()


def test_the_repeats_needed_are_given_for_one_feature_and_for_all_together():
    plan = pd.DataFrame(
        {"planned_effect": [1.0, np.nan], "planned_sd": [0.35, np.nan], "alpha_planned": 0.025}
    )
    both = with_all_features(plan.assign(repeats_needed=[4.0, np.nan]), 5, 0.8)
    alone = repeats_needed(1.0, 0.35, 0.025)
    assert both["repeats_needed_all"].iloc[0] == repeats_needed(1.0, 0.35, 0.005) > alone
    assert np.isnan(both["repeats_needed_all"].iloc[1])
    # Planned for 95% of experiments, all features together ask for as many of them.
    sure = plan.assign(planned_effect=1.0, planned_sd=1.0)
    assert repeats_needed(1.0, 1.0, 0.025, 0.95) == 18
    assert with_all_features(sure, 2, 0.95)["repeats_needed_all"].iloc[0] == 21
    page = _plan_table([("AR", "kd", "×0.41", "3", "5", "3", "cells")])
    assert "this feature alone" in page and "all features together" in page
    assert "together" not in _plan_table([("AR", "kd", "×0.41", "3", "–", "3", "cells")])


# --- answers that agree ----------------------------------------------------------------------

LIGHT = ("The light is uneven in DAPI", frozenset())
NOT_SEEN = "Not looked at: whether the outlines fit the images."


def _report(conditions, status=Status.OK):
    layout = pd.DataFrame({"condition": conditions})
    seen = SimpleNamespace(layout=layout, settings={"condition_col": "condition"})
    document = microscopist_report()
    statuses = {**document.statuses, "overview": status, "conditions": Status.OK}
    document = replace(document, statuses=statuses)
    return Report({"overview": seen}, document, Setup(readout="x"), {}, {})


def test_the_data_are_never_green_with_something_to_solve_first():
    result = with_findings(_report(["a", "b"]), Findings((LIGHT,), ()))
    assert result.document.statuses["overview"] is Status.CAUTION
    assert "1 thing to solve first" in result.document.headlines["overview"]
    assert result.document.statuses["conditions"] is Status.OK  # it names no condition


def test_a_single_condition_is_not_said_to_be_compared():
    result = with_findings(_report(["tissue"]), Findings((LIGHT,), ()))
    own = result.results["findings"]
    for text in ("\n".join(findings_text(own)), findings_card(own)[0]):
        assert "Before you read the results" in text
        assert "compare" not in text.replace("before-compare", "") and "conditions" not in text
    several = with_findings(_report(["a", "b"]), Findings((LIGHT,), ())).results["findings"]
    assert "Check first" in findings_card(several)[0]


def test_a_warning_on_the_outlines_is_not_denied_under_it():
    warned = Findings((("Many cells may have no outline in a", frozenset({"a"})),), (NOT_SEEN,))
    text = " ".join(findings_text(warned)[0].split())
    assert OUTLINES in text and "Not looked at" not in text
    light = " ".join(findings_text(Findings((LIGHT,), (NOT_SEEN,)))[0].split())
    assert NOT_SEEN in light
