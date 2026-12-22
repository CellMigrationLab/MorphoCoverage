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
from _helpers_workflows import _sets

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
    figures = plots(objects, fovs, setup, features=[feature], ranking=result.discovery, n_boot=20)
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
    columns = ["d", "p_cells", "q_cells", "p_paired", "q_paired", "change"]
    main = pd.read_json(Path(__file__).parent / "report_beside_main.json", orient="split")
    main = main.set_index(["feature", "condition"])
    np.testing.assert_allclose(
        tests[columns].to_numpy(float), main.loc[tests.index, columns].to_numpy(float), rtol=1e-6
    )
    assert list(tests["evidence_level"]) == list(main.loc[tests.index, "evidence_level"])
    html_report(result, objects, fovs, tmp_path)
    pairs = pd.read_csv(tmp_path / "figures" / "Round_pairs.csv")
    assert list(pairs.columns)[-1] == "values" and set(pairs["values"]) == {"raw", "normalised"}
    d = {"raw": [-2.01705, -2.2319, -0.23246], "normalised": [-1.98716, -2.1095, -0.225662]}
    q = {"raw": [0.00075, 0.00075, 0.204], "normalised": [0.00075, 0.00075, 0.2135]}
    for values, rows in pairs.groupby("values"):
        np.testing.assert_allclose(rows["d"], d[values], rtol=1e-5)
        np.testing.assert_allclose(rows["q"], q[values], rtol=1e-5)
        np.testing.assert_allclose(rows["q_paired"], [0.000748781, 0.0038596, 0.279445], rtol=1e-5)


def test_a_raw_figure_names_its_values_and_shows_the_discoverys_own_numbers(public):
    result, objects, fovs, setup = public
    [figure] = _figure(result, objects, fovs, setup, "Round")
    found = figure.report_result
    tests = result.discovery.tests.query("feature == 'Round'")
    assert found.rows == [
        [r.condition, f"{r.d:+.2f}", p_value(r.q_cells), change(r.change), p_value(r.q_paired)]
        for r in tests.itertuples()
    ]
    assert "against siCTRL: on normalised values" in found.title
    # The pair of the two siRNAs has no result in the report, so no row.
    assert len(figure.pairwise) == 3 and len(found.rows) == 2
    words = _words(figure)
    assert "(B) and (C): statistics on raw values" in words and found.title in words
    assert "exploratory: it describes the cells imaged" in words
    assert "reproducible across biological repeats" in found.notes[-1]


def test_nothing_overlaps_in_the_static_figure(public):
    result, objects, fovs, setup = public
    [figure] = _figure(result, objects, fovs, setup, "Round")
    boxes = [t.get_window_extent() for t in figure.texts]
    boxes += [ax.get_tightbbox() for ax in figure.axes]
    for i, one in enumerate(boxes):
        assert one.y0 >= 0 and one.x0 >= 0 and one.x1 <= figure.bbox.x1
        assert not [j for j, two in enumerate(boxes[:i]) if one.overlaps(two)]


def test_a_normalised_figure_only_gains_its_label(public):
    result, objects, fovs, setup = public
    normalised = replace(setup, normalize="control_mean")
    [figure] = _figure(result, objects, fovs, normalised, "Round")
    assert figure.report_result is None
    words = _words(figure)
    assert "statistics on normalised values" in words and "The report's result" not in words


def test_the_page_shows_each_views_label_and_the_result_with_the_raw_view(public, tmp_path):
    result, objects, fovs, _ = public
    page = html_report(result, objects, fovs, tmp_path).read_text(encoding="utf-8")
    block = page[page.index('<div class="feature" data-spec="Round"') :]
    block = block[: block.index('<div class="figure-legend">')]
    assert block.count('data-view="raw">Statistics <strong>on raw values') == 2
    assert block.count('data-view="normalised" hidden>Statistics <strong>on normalised') == 2
    beside = re.search(r'<div class="beside" data-view="raw">(.*)', block, re.DOTALL).group(1)
    assert beside.count("<tr><td>") == 2 and "on normalised values" in beside
    assert "querySelectorAll('[data-view]')" in page


@pytest.mark.parametrize("held", [1, 2])
def test_one_or_two_repeats_say_why_there_is_no_test_across_repeats(held):
    case = _case({"ctrl": REPEATS[:held], "siA": REPEATS[:held]}, {"siA": 0.4})
    [figure] = _figure(*case)
    found = figure.report_result
    assert found.columns == ["condition", "d", "adjusted p, nucleus level", "change"]
    assert "fewer than 3 biological repeats hold a condition and the control" in found.notes[-1]
    assert "it describes the nuclei imaged" in found.notes[0]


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
    assert len(figure.axes) == 1 and "(B) and (C)" not in _words(figure)
    found = figure.report_result
    assert "over the whole table" in found.title and len(found.rows) == 1
    assert "biological repeats" in found.notes[-1]


def test_a_control_mean_that_cannot_divide_is_said_with_the_reason():
    def signed(objects):
        return objects.assign(area=objects["area"] - 20)

    case = _case({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4}, signed)
    [figure] = _figure(*case)
    found = figure.report_result
    assert not case[0].discovery.tests.query("feature == 'area'")["normalised"].any()
    assert found.title.endswith("also on raw values")
    assert "the control mean of 'area' is negative" in found.notes[0]
    # The other feature is normalised, as the report read it.
    assert "on normalised values" in _figure(*case, "length")[0].report_result.title


def test_without_the_reports_discovery_there_is_no_result():
    objects, fovs = _sets({"ctrl": REPEATS, "siA": REPEATS}, {"siA": 0.4})
    setup = Setup(readout="area", control=CONTROL)
    [figure] = plots(objects, fovs, setup, n_boot=20)["area"]
    assert figure.report_result is None and "on raw values" in _words(figure)
