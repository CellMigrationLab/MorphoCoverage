"""The values a feature figure's statistics use, and the report's normalised result beside a
raw plot (``workflows._report_beside``): read from the discovery, never computed again."""

from __future__ import annotations

import re
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers_workflows import _rare, _sets

from morphocoverage._wording import change, p_value
from morphocoverage.workflows import Setup, html_report, plots, report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "lab"))
import catalog

REPEATS = ["R1", "R2", "R3"]
CONTROL = {"condition": "ctrl"}


def _run(objects, fovs, setup):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return report(objects, fovs, setup)


def _figure(result, objects, fovs, setup, feature="area"):
    figures = plots(objects, fovs, setup, features=[feature], ranking=result.discovery)
    return figures[feature]


def _words(figure):
    return " ".join(" ".join(t.get_text() for t in figure.texts).split())


def _case(layout, shifts, change_table=None, **settings):
    objects, fovs = _sets(layout, shifts)
    if change_table is not None:
        objects = change_table(objects)
    options = {"control": CONTROL, "observation_unit": "nucleus", **settings}
    setup = Setup(readout="area", features=["area", "length"], **options)
    return _run(objects, fovs, setup), objects, fovs, setup


@pytest.fixture(scope="module")
def public():
    """The Round of the published CCT8 cells (CC BY 4.0, data/lab/cct8_cdm_morphology)."""
    data = catalog.load("cct8_cdm_morphology")
    setup = Setup(
        readout="Area",
        features=["Area", "Round"],
        control=data.control,
        observation_unit=data.observation_unit,
    )
    return _run(data.objects, data.fovs, setup), data.objects, data.fovs, setup


def test_no_number_of_the_report_or_the_pairs_changed(public, tmp_path):
    # The numbers of main at f970bb5c, before the result was written beside the raw plots.
    result, objects, fovs, _ = public
    tests = result.discovery.tests.set_index(["feature", "condition"])
    columns = ["d", "p_cells", "p_paired", "change"]
    main = pd.read_json(Path(__file__).parent / "report_beside_main.json", orient="split")
    main = main.set_index(["feature", "condition"])
    np.testing.assert_allclose(
        tests[columns].to_numpy(float), main.loc[tests.index, columns].to_numpy(float), rtol=1e-6
    )
    assert list(tests["evidence_level"]) == list(main.loc[tests.index, "evidence_level"])
    html_report(result, objects, fovs, tmp_path)
    pairs = pd.read_csv(tmp_path / "figures" / "Round_pairs.csv")
    # One row for each pair, whatever values are drawn; every raw value pooled beside it.
    np.testing.assert_allclose(pairs["d_all"], [-2.01705, -2.2319, -0.23246], rtol=1e-5)
    against = pairs[pairs["first"].eq("siCTRL")]
    assert len(pairs) == 3 and len(against) == 2
    for ours, reported in (("d", "d"), ("p", "p_cells"), ("p_paired", "p_paired")):
        sign = -1 if ours == "d" else 1  # the pair is the control minus the condition
        np.testing.assert_allclose(
            sign * against[ours], main.loc["Round"].loc[against["second"], reported], rtol=1e-4
        )


def test_a_raw_figure_names_its_values_and_shows_the_discoverys_own_numbers(public):
    result, objects, fovs, setup = public
    [figure] = _figure(result, objects, fovs, setup, "Round")
    found = figure.report_result
    tests = result.discovery.tests.query("feature == 'Round'")
    assert found.rows == [
        [
            r.condition,
            f"{r.d:+.2f}",
            p_value(r.p_cells),
            change(r.change),
            change(r.median_change),  # beside the mean (owner, 26 December 2026)
            p_value(r.p_paired),
        ]
        for r in tests.itertuples()
    ]
    assert "compared with siCTRL (normalised values)" in found.title
    # The pair of the two siRNAs has no result in the report, so no row.
    assert len(figure.pairwise) == 3 and len(found.rows) == 2
    words = _words(figure)
    assert "calculated on normalised values" in words and "on raw values" not in words
    assert "in the repeats that hold both conditions" in words
    assert "ompares the log ratios of the repeat means" in words
    assert found.title not in words  # the page has the table, in Details
    assert not any("corrected" in note for note in found.notes)
    assert "Exploratory: it describes the observations imaged" in words


def test_nothing_overlaps_in_the_static_figure(public):
    result, objects, fovs, setup = public
    [figure] = _figure(result, objects, fovs, setup, "Round")
    boxes = [t.get_window_extent() for t in figure.texts]
    boxes += [ax.get_tightbbox() for ax in figure.axes]
    for i, one in enumerate(boxes):
        assert one.y0 >= 0 and one.x0 >= 0 and one.x1 <= figure.bbox.x1
        assert not [j for j, two in enumerate(boxes[:i]) if one.overlaps(two)]


def test_a_normalised_figure_shows_the_same_numbers(public):
    result, objects, fovs, setup = public
    normalised = replace(setup, normalize="control_mean")
    [figure] = _figure(result, objects, fovs, normalised, "Round")
    [raw] = _figure(result, objects, fovs, setup, "Round")
    assert figure.report_result == raw.report_result
    pd.testing.assert_frame_equal(figure.pairwise, raw.pairwise)


def test_the_page_shows_one_label_and_one_result_for_both_views(public, tmp_path):
    result, objects, fovs, _ = public
    page = html_report(result, objects, fovs, tmp_path).read_text(encoding="utf-8")
    block = page[page.index('<div class="feature" data-spec="Round"') :]
    block = block.split('<div class="feature"', 2)[1]
    assert block.count("<strong>Calculated on normalised values") == 2
    assert block.count("<strong>Compares the log ratios of the repeat means") == 1
    assert block.index("<summary>Details</summary>") < block.index('<div class="beside">')
    beside = re.search(r'<div class="beside">(.*)', block, re.DOTALL).group(1)
    assert beside.count("<tr><td>") == 2 and "(normalised values)" in beside
    assert "querySelectorAll('[data-view]')" in page


@pytest.mark.parametrize("held", [1, 2])
def test_one_or_two_repeats_say_why_there_is_no_test_across_repeats(held):
    case = _case({"ctrl": REPEATS[:held], "siA": REPEATS[:held]}, {"siA": 0.4})
    [figure] = _figure(*case)
    found = figure.report_result
    fold = "fold change of the"
    named = ["condition", "Cohen's d", "p, randomization test"]
    assert found.columns == [*named, f"{fold} mean", f"{fold} median"]
    assert "fewer than 3 biological repeats hold a condition and the control" in found.notes[-1]


def test_fourteen_conditions_each_have_one_row_in_their_part():
    names = [f"si{i:02d}" for i in range(13)]
    case = _case({c: REPEATS for c in ["ctrl", *names]}, {"si00": 0.5})
    parts = _figure(*case)
    assert len(parts) == 2
    assert sorted(row[0] for f in parts for row in f.report_result.rows) == names


def test_several_controls_name_each_comparison():
    layout = {c: REPEATS for c in ("ctrl", "siA", "other", "siB")}
    control = {"condition": {"ctrl": ["siA"], "other": ["siB"]}}
    [figure] = _figure(*_case(layout, {"siA": 0.4}, control=control))
    found = figure.report_result
    assert [row[0] for row in found.rows] == ["siA vs ctrl", "siB vs other"]
    assert "each against its own control" in found.title


def test_an_unpaired_design_has_its_result_without_the_panels():
    layout = {"ctrl": ["R1", "R2", "R3"], "siA": ["R4", "R5", "R6"]}
    [figure] = _figure(*_case(layout, {"siA": 0.4}, design="unpaired"))
    assert len(figure.axes) == 1 and "(B):" not in _words(figure)
    found = figure.report_result
    assert len(found.rows) == 1 and found.columns[-1] == "p, Welch t-test"
    assert "exploratory" in " ".join(found.notes)


def test_a_feature_with_negative_values_is_said_with_the_reason():
    def signed(objects):
        return objects.assign(area=objects["area"] - 20)

    case = _case({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4}, signed)
    [figure] = _figure(*case)
    found = figure.report_result
    assert not case[0].discovery.tests.query("feature == 'area'")["normalised"].any()
    assert found.title.endswith("(raw values)")
    assert "the feature has negative values" in found.notes[0]
    # The other feature is normalised, as the report read it.
    assert "(normalised values)" in _figure(*case, "length")[0].report_result.title


def test_a_feature_with_a_zero_says_that_its_repeat_means_are_raw():
    def with_a_zero(objects):
        return objects.assign(area=objects["area"].where(objects.index != 0, 0.0))

    case = _case({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4}, with_a_zero)
    title = _figure(*case)[0].report_result.title
    assert title.endswith("(normalised values; the change and the paired t-test on raw values)")


def test_without_the_reports_discovery_there_is_no_result():
    objects, fovs = _sets({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4})
    setup = Setup(readout="area", control=CONTROL)
    [figure] = plots(objects, fovs, setup)["area"]
    words = _words(figure)
    assert figure.report_result is None and "calculated on normalised values" in words


def test_the_paired_p_is_the_same_in_both_views_when_it_compares_log_ratios(public):
    result, objects, fovs, setup = public
    [raw] = _figure(result, objects, fovs, setup, "Round")
    [normalised] = _figure(result, objects, fovs, replace(setup, normalize="control_mean"), "Round")
    assert set(raw.pairwise["paired_values"]) == {"log ratios"}
    np.testing.assert_allclose(raw.pairwise["p_paired"], normalised.pairwise["p_paired"])


def test_panel_c_says_when_it_compares_the_differences_of_the_values_drawn():
    def signed(objects):
        return objects.assign(area=objects["area"] - 20)

    [figure] = _figure(*_case({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4}, signed))
    assert any(
        "The change is a difference of the raw means" in note for note in figure.report_result.notes
    )


@pytest.mark.parametrize("missing", [["siA"], ["siA", "siB"]])
def test_a_condition_without_an_exploratory_test_says_nothing_on_its_values(missing):
    # A test that did not run has no d and ``normalised`` False (too few values, #801).
    layout = {c: REPEATS for c in ("ctrl", "siA", "siB")}
    result, objects, fovs, setup = _case(layout, {"siA": 0.4})
    tests = result.discovery.tests.copy()
    left = tests["condition"].isin(missing)
    tests.loc[left, ["d", "p_cells"]] = np.nan
    tests.loc[left, "normalised"] = False
    tests.loc[left, "status"] = "too few values"
    ranking = replace(result.discovery, tests=tests)
    [figure] = plots(objects, fovs, setup, features=["area"], ranking=ranking)["area"]
    found = figure.report_result
    said = " ".join([found.title, *found.notes])
    assert "raw values too" not in said and "also on raw" not in said
    assert "positive control mean" not in said and "but on raw values" not in said
    assert f"No nucleus-level test for {' and '.join(missing)}: too few values." in found.notes
    assert ("normalised values" in found.title) == (len(missing) == 1)
    assert ("Cohen's d" in found.columns) == (len(missing) == 1)
    assert "p, paired t-test" in found.columns


def test_a_constant_feature_gives_no_values_in_the_title():
    def constant(objects):
        return objects.assign(length=7.0)

    case = _case({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4}, constant)
    [figure] = _figure(*case, "length")
    found = figure.report_result
    assert found.title == "Results for this feature, compared with ctrl"
    assert any("one value everywhere" in note for note in found.notes)
    assert "(B):" not in _words(figure)


@pytest.mark.parametrize("signed", [False, True])
def test_only_the_comparison_that_could_not_be_normalised_is_named_raw(signed):
    """A control of zeros cannot divide its own condition; a feature with negative values is
    raw for every condition (owner, 29 December 2026)."""

    def changed(objects):
        zero = np.where(objects["condition"] == "other", 0, objects["area"])
        return objects.assign(area=objects["area"] - objects["area"].mean() if signed else zero)

    layout = {c: REPEATS for c in ("ctrl", "siA", "other", "siB")}
    control = {"condition": {"ctrl": ["siA"], "other": ["siB"]}}
    [figure] = _figure(*_case(layout, {"siA": 0.4}, changed, control=control))
    found = figure.report_result
    if signed:
        assert found.title.endswith("against its own control (raw values)")
        assert found.notes[0] == (
            "Raw values, since the feature has negative values, so a ratio to the control has "
            "no meaning."
        )
        return
    assert found.title.endswith(
        "but raw values for siB vs other; the change and the paired t-test on raw values)"
    )
    assert found.notes[0].startswith("Raw values for siB vs other, since a feature is normalised")
    assert "the control mean is zero for area" in found.notes[0]


def test_the_share_of_a_rare_state_says_that_the_panels_use_the_cells():
    def label(objects):
        chance = np.where(objects["condition"] == "siA", 0.4, 0.2)
        return objects.assign(mitotic=np.random.default_rng(4).random(len(objects)) < chance)

    layout = {"ctrl": REPEATS, "siA": REPEATS}
    case = _case(layout, {"siA": 0.4}, label, rare=_rare(), rare_label="mitotic")
    words = _words(_figure(*case, "mitotic share")[0])
    assert "on the nuclei, each 1 (in the state) or 0, as normalised values" in words
    assert "each point above is the share of a field" in words
    assert "the values drawn above" not in words


def test_the_panels_of_long_names_stay_inside_the_figure():
    control = "non-targeting control siRNA pool number five (Dharmacon)"
    other = "siRNA against integrin subunit beta 1 lot 2026-01 pool"
    layout = {control: REPEATS, other: REPEATS}
    [figure] = _figure(*_case(layout, {other: 0.4}, control={"condition": control}))
    boxes = [ax.get_tightbbox() for ax in figure.axes]
    assert min(b.x0 for b in boxes) >= 0 and max(b.x1 for b in boxes) <= figure.bbox.x1


def test_a_table_with_one_value_per_repeat_never_says_that_raw_values_were_needed():
    # One blot per repeat: the exploratory test may not run (#801), and that says nothing on
    # the values.
    _, objects, fovs, setup = _case({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4})
    objects = objects.groupby(["condition", "biological_repeat"]).head(1).reset_index(drop=True)
    result = _run(objects, fovs, setup)
    [figure] = _figure(result, objects, fovs, setup)
    found = figure.report_result
    said = " ".join([found.title, *found.notes])
    assert "raw values" not in said and "positive control mean" not in said
    assert found.rows[0][0] == "siA" and "p, paired t-test" in found.columns
