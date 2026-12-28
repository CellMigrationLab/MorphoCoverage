"""Did I image enough? for every feature alike (owner, 2026-10-01): the report is neutral, so
“Did I image enough?” asks each feature the same questions, a summary table first and then one
feature at a time, and says when it is enough as well as when it is not."""

from __future__ import annotations

import re
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from _helpers_embedding import SEVERAL, _several
from _helpers_feature_tables import COLUMNS, _cells, _fingerprint_data, _fingerprint_setup, _table
from _helpers_html import _tables

from morphocoverage._style import Status
from morphocoverage.feature_tables import attach_feature_tables
from morphocoverage.multivariate_outcomes import CentroidError, CovarianceError
from morphocoverage.retrospective.criteria import OutcomeCriterion
from morphocoverage.sampling_unit import result_rules as rules
from morphocoverage.sampling_unit.contrast import condition_contrast, contrasts_by_feature
from morphocoverage.sampling_unit.contrast_text import _name as contrast_name
from morphocoverage.workflows import _html_tabs, report
from morphocoverage.workflows._enough_targets import fingerprint_lines, fingerprint_precision
from morphocoverage.workflows._feature_space import attached
from morphocoverage.workflows._html_answers import enough_view
from morphocoverage.workflows._html_tabs import TABS_AT_MOST, tabs_html
from morphocoverage.workflows._said import enough_rows, words_of
from morphocoverage.workflows.answers import enough
from morphocoverage.workflows.answers.words import Words
from morphocoverage.workflows.setup import PositiveControl, Setup, default_novelty

SETUP = Setup(
    readout="area",
    features=("area", "speed", "aspect"),
    control={"condition": "ctrl"},
    observation_unit="cell",
)


@pytest.fixture(scope="module")
def result():
    objects, fovs = _tables()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(objects, fovs, SETUP)


def test_the_light_contrast_leaves_out_the_cell_level_test_only():
    objects, fovs = _tables()
    common = {"feature": "area", "control": {"condition": "ctrl"}, "observation_unit": "cell"}
    full = condition_contrast(objects, fovs, **common)
    light = condition_contrast(objects, fovs, cell_test=False, **common)
    assert light.cells.empty and not full.cells.empty
    columns = ["d_low", "d_high", "resolved", "small", "beyond"]
    pd.testing.assert_frame_equal(light.table[columns], full.table[columns])


def test_features_compared_together_give_what_each_gives_alone():
    objects, fovs = _tables()
    common = {"control": {"condition": "ctrl"}, "observation_unit": "cell"}
    together = contrasts_by_feature(objects, fovs, {"area": None, "speed": "ratio"}, **common)
    for found, (feature, scale) in zip(together, (("area", None), ("speed", "ratio")), strict=True):
        alone = condition_contrast(objects, fovs, feature=feature, scale=scale, **common)
        assert found.settings == alone.settings
        for name in ("table", "repeats", "plan", "cells"):
            pd.testing.assert_frame_equal(getattr(found, name), getattr(alone, name))


def test_each_feature_is_asked_and_the_answer_says_enough_too(result):
    assert list(result.results["enough_features"].contrasts) == ["area", "speed", "aspect"]
    assert result.document.statuses["enough"] is Status.CAUTION
    # 2 fields a side: other fields could move each.
    said = "No (0 of 3 results). 1 reproducible, size uncertain"
    assert result.document.headlines["enough"] == said


def test_every_result_enough_is_said_and_marked_enough(result):
    table = result.results["answers"].table
    table = table.assign(imaged=rules.ENOUGH, repeats_judged=3, wells=2)
    assert enough.line(Words(), table) == "Yes, for all 3 features."
    assert enough.line(Words(), table.iloc[:1]) == "Yes."
    assert enough.status(table) is Status.OK


def test_the_text_has_the_answers_of_the_page_then_the_rules_and_nothing_older(result):
    table = result.results["answers"].table
    words = words_of(result.results, result.setup, result.settings)
    for text in (result.document.short["enough"], result.document.sections["enough"]):
        said = [" ".join(line.split()) for line in text.splitlines()]
        rows = [f"{r.feature} {r.condition} {enough.answer(words, r)}" for r in table.itertuples()]
        first = said.index("feature condition Imaged enough?")
        assert said[first + 1 : first + 4] == rows
        for old in ("Each feature alike", "to show the rest", "difference from the control show"):
            assert old not in text
    short = result.document.short["enough"]
    assert short.index("aspect") < short.index("The stopping rules, as optimise and live run them")


def test_a_long_table_says_how_many_more_the_file_has(result):
    answers = result.results["answers"]
    long = replace(answers, table=pd.concat([answers.table] * 9, ignore_index=True))
    text = enough_rows(Words(), {"answers": long})
    assert len(text.splitlines()) == 1 + 20 + 1
    assert text.endswith("  7 more in results_and_advice.csv.")


def test_up_to_twelve_tabs_then_a_list_to_search():
    items = [(f"f{i}", "✅", f"<p>{i}</p>") for i in range(TABS_AT_MOST)]
    assert tabs_html("t", items, "Features").count('role="tab"') == TABS_AT_MOST
    many = tabs_html("t", [*items, ("last", "", "<p>last</p>")], "Features")
    assert 'role="tab"' not in many and 'class="feature-tabs picker"' in many
    assert 'placeholder="Find one of 13 features"' in many
    assert many.count("<option") == 13 and '<option value="0" selected>✅ f0</option>' in many
    assert many.count('class="tab-panel"') == 13 and many.count(" hidden>") == 12
    assert '<h4 class="panel-name">✅ f0</h4>' not in many and '"panel-name">f0 ✅</h4>' in many


def test_the_tests_behind_the_reading_are_cut_by_kind():
    text = (
        "  Analysis: per field.\n  Across the repeats: paired t.\n    a row\n"
        "  Cell-level screen: 3 candidates.\n  ⚠️ one caution.\n"
        "  Assumptions: fields independent."
    )
    head, blocks, tail = _html_tabs.test_blocks(text)
    assert head == ["  Analysis: per field."]
    assert list(blocks) == ["Across repeats", "Cell-level screen"]
    assert "a row" in blocks["Across repeats"][0]
    assert tail == ["  ⚠️ one caution.", "  Assumptions: fields independent."]


def test_a_repeat_the_folders_did_not_have_is_not_named():
    single = {"condition": "drug", "control_condition": "ctrl", "biological_repeat": "single"}
    assert contrast_name(single, "biological_repeat") == "drug vs ctrl"


def test_a_feature_without_one_comparison_stays_in_the_table():
    """#252: a feature measured in one field per condition and repeat has no interval in any
    comparison; it was dropped, and the answer read "of 2 features: enough for both" (✅)."""
    objects, fovs = _tables()
    first = fovs.groupby(["condition", "biological_repeat"])["image_file"].first()
    objects["spots"] = objects["area"].where(objects["image_file"].isin(first))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        made = report(objects, fovs, replace(SETUP, features=("area", "spots")))
    words = words_of(made.results, made.setup, made.settings)
    view = enough_view(words, made.results["answers"], [])
    assert "spots Not known: " in " ".join(re.sub("<[^>]+>", " ", view).split())


def _weak_positive(**control):
    """A positive control 0.7 SD away (rarely recognized) and a treatment 3 SD away, both
    features, 3 repeats of 8 fields of 20 cells."""
    rng = np.random.default_rng(0)
    objects, fovs = [], []
    for repeat in ("R1", "R2", "R3"):
        for condition, shift in (("ctrl", 0.0), ("trt", 3.0), ("pos", 0.7)):
            for i in range(8):
                field = {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "repeat_group": repeat,
                    "image_file": f"{repeat}_{condition}_{i}",
                }
                fovs.append(field)
                values = 10 + shift + rng.normal(0, 0.1, 2) + rng.normal(size=(20, 2))
                objects += [{**field, "area": a, "speed": s} for a, s in values]
    setup = Setup(
        readout="area",
        features=("area", "speed"),
        control={"condition": "ctrl"},
        observation_unit="cell",
        positive=PositiveControl({"condition": "pos"}, fovs_seen=5, **control),
        novelty=default_novelty(["area", "speed"]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(pd.DataFrame(objects), pd.DataFrame(fovs), setup).document


def test_a_weak_representation_is_kept_with_several_features():
    """#510: the answer over the features replaced the readout's, with it the warning of the
    positive control. The answer is about the fields only; the text keeps the warning."""
    document = _weak_positive()
    for text in (document.short["enough"], document.sections["enough"]):
        flat = " ".join(text.split())
        assert flat.count("misses the positive control: fields of the declared positive") == 1
        assert text.index("Imaged enough?") < text.index("misses the positive control")


def test_planted_objects_that_cannot_be_tested_are_named():
    """#270: 40 objects to plant from fields of 20: nothing was planted, and the text says that
    the small state was not checked."""
    document = _weak_positive(planted_objects=40)
    assert "Small-state representation not assessed" in document.short["enough"]


def test_a_small_pilot_group_is_not_assessable_and_named_never_lowering_k():
    setup = _fingerprint_setup()
    alone = fingerprint_precision(*_fingerprint_data(False), setup)
    with_pilot = fingerprint_precision(*_fingerprint_data(True), setup)
    # k = a fifth of the median group's 150 cells, capped at the 30 columns (audit 8 A6).
    assert set(alone["components"]) == set(with_pilot["components"]) == {30}
    pilot = with_pilot[with_pilot["condition"] == "pilot"].iloc[0]
    assert pilot["small"] and pilot["met"] is None
    others = with_pilot[with_pilot["condition"] != "pilot"].reset_index(drop=True)
    assert others["met"].tolist() == alone["met"].tolist()
    text = " ".join(" ".join(fingerprint_lines(with_pilot, "group", "fields", unit="cell")).split())
    assert "not assessable in pilot · repeat R1, holding fewer than 5 k, 150 cells)" in text
    assert "Not judged in 1 group: too few observations for the common k." in text


def test_a_fingerprint_criterion_is_judged_alike_wherever_it_is_listed():
    """Each criterion took the next random halves of the group's fields, so the order in which
    two were declared, or adding one, changed the other's error and verdict."""
    objects, fovs = _fingerprint_data(False)
    columns = COLUMNS[:3]
    covariance, centroid = (
        OutcomeCriterion(metric(columns, True), 0.3, "lower_is_better", name)
        for metric, name in ((CovarianceError, "covariance"), (CentroidError, "centroid"))
    )

    def judged(*criteria):
        setup = Setup(
            fingerprint=criteria, feature_tables={"DINO": COLUMNS}, observation_unit="cell"
        )
        rows = fingerprint_precision(objects, fovs, setup)
        return {k: v.reset_index(drop=True) for k, v in rows.groupby("criterion")}

    alone, first, second = (
        judged(covariance),
        judged(covariance, centroid),
        judged(centroid, covariance),
    )
    for other in (first, second):
        pd.testing.assert_frame_equal(other["covariance"], alone["covariance"])
    pd.testing.assert_frame_equal(first["centroid"], second["centroid"])


def test_with_several_controls_the_fingerprint_names_the_cells_without_their_own_control():
    objects, fovs, tables = _several()
    criterion = OutcomeCriterion(
        CovarianceError(("area", "fib_len"), True), 0.5, "lower_is_better", "shape"
    )
    setup = Setup(
        readout="area",
        features=("area", "fib_len", "fib_w"),
        control=SEVERAL,
        normalize="control_mean",
        fingerprint=(criterion,),
        observation_unit="cell",
    )
    merged, setup, _ = attached(objects, fovs, setup, {"fiber": tables["fiber"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = fingerprint_precision(merged, fovs, setup)
    assert int(rows["left_out"].sum()) == 0 and int(rows["no_own_control"].sum()) == 18
    text = " ".join(" ".join(fingerprint_lines(rows, "group", "fields", unit="cell")).split())
    assert "18 cells of b1 in R1 left out: no own control." in text
    assert "missing value" not in text


def test_each_tables_fingerprint_has_its_own_verdict_and_line():
    objects, fovs, _ = _cells(fields=6, cells=5, conditions=("ctrl", "a"))
    objects["area"] = np.random.default_rng(2).normal(size=len(objects))
    objects["shape"] = np.random.default_rng(3).normal(size=len(objects))
    rng = np.random.default_rng(1)
    table = _table(objects, rng.normal(size=(len(objects), 3)), "e")
    table.loc[0, "e1"] = np.nan  # a missing value: that cell left out of DINO's fingerprint
    merged = attach_feature_tables(objects, fovs, {"DINO": table}).objects
    fingerprint = tuple(
        OutcomeCriterion(CovarianceError(columns, True), 5.0, "lower_is_better", words)
        for columns, words in (
            (("area", "shape"), "the covariance of the standardised features within 500%"),
            (("e0", "e1", "e2"), "the covariance of the standardised DINO columns within 500%"),
        )
    )
    setup = Setup(
        readout="area",
        features=("area", "shape"),
        fingerprint=fingerprint,
        feature_tables={"DINO": ("e0", "e1", "e2")},
        observation_unit="cell",
    )
    precision = fingerprint_precision(merged, fovs, setup)
    assert set(precision["table"]) == {"the explainable features", "DINO"}
    assert precision.loc[precision["table"] == "DINO", "left_out"].sum() == 1
    text = " ".join(" ".join(fingerprint_lines(precision, "well", "fields", unit="cell")).split())
    assert "The covariance fingerprint of the explainable features (the covariance" in text
    assert "The covariance fingerprint of DINO (the covariance of the standardised DINO" in text
    assert "1 cell with a missing value of its columns left out." in text
