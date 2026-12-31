"""“Which conditions are more similar to each other?” (owner, 28 December 2026): the distances,
tests and tree on data whose answer is known, and the section and the clustered heatmap on the
page."""

import json
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text
from scipy import stats

from morphocoverage._repeat_statistics import rank_correlations
from morphocoverage._table_weights import Tables
from morphocoverage.sampling_unit._condition_similarity import (
    Observed,
    condition_similarity,
    feature_weights,
    furthest,
    scaled,
)
from morphocoverage.sampling_unit._text_bank import section
from morphocoverage.workflows import Setup, _html_similar, html_report, report
from morphocoverage.workflows._html_similar import CSV
from morphocoverage.workflows.answers import overall

SHIFTS = {"ctrl": 0.0, "near": 0.1, "far": 2.0, "far2": 2.1}


def _cells(shifts=SHIFTS, repeats=3, fields=8, cells=15, seed=0, skip=()):
    """Cells of three features, ``size`` a copy of ``area``; ``skip``: (condition, repeat) not
    imaged."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(repeats):
        for name, shift in shifts.items():
            if (name, r) in skip:
                continue
            for f in range(fields):
                block = rng.normal(0, 1, (cells, 2)) + rng.normal(0, 0.1, 2) + shift + 5 * r
                for a, c in block:
                    rows.append((name, f"r{r}", f"{name}_{r}_{f}", a, 3 * a + 1, c))
    return pd.DataFrame(rows, columns=["condition", "repeat", "field", "area", "size", "speed"])


def _compare(table, control="ctrl", names=None, **given):
    condition, repeat, field = (table[c].to_numpy(object) for c in ("condition", "repeat", "field"))
    z = scaled(table[["area", "size", "speed"]].to_numpy(float), condition, repeat, control)
    given = {"permutations": 399, "redraws": 100, **given}
    names = names or list(dict.fromkeys(condition))
    return condition_similarity(
        z, Observed(condition, repeat, field), conditions=names, control=control, **given
    )


def _at(found, square, one, other):
    i, j = found.conditions.index(one), found.conditions.index(other)
    return getattr(found, square)[i, j]


def test_conditions_that_are_alike_are_near_and_shifted_ones_far():
    found = _compare(_cells())
    assert _at(found, "distance", "far", "far2") < 0.4 < _at(found, "distance", "ctrl", "far")
    # The shift is 2 SD; mixing the fields of conditions this far apart gives about 0.45 SD.
    assert 1.3 < _at(found, "distance", "ctrl", "far") < 2.0
    assert _at(found, "p", "ctrl", "far") == pytest.approx(1 / 400)
    assert _at(found, "p_repeats", "ctrl", "far") < 0.05
    np.testing.assert_allclose(found.distance, found.distance.T)
    # The tree joins the two alike pairs, and both come back when the fields are drawn again.
    order = [found.conditions[i] for i in found.tree.order]
    assert {frozenset(order[:2]), frozenset(order[2:])} == {
        frozenset(("ctrl", "near")), frozenset(("far", "far2"))
    }  # fmt: skip
    assert (found.support[:2] > 0.9).all()


def test_a_shift_of_a_whole_repeat_changes_nothing():
    table = _cells()
    moved = table.copy()
    moved.loc[moved["repeat"] == "r1", ["area", "size", "speed"]] += 100
    first, second = _compare(table), _compare(moved)
    np.testing.assert_allclose(first.distance, second.distance, atol=1e-6)


def test_rank_correlations_are_scipys():
    values = np.random.default_rng(3).normal(size=(60, 4))
    values[:, 1] += values[:, 0]
    np.testing.assert_allclose(rank_correlations(values), stats.spearmanr(values).statistic)


def test_the_same_seed_gives_the_same_numbers():
    first, second = _compare(_cells()), _compare(_cells())
    np.testing.assert_array_equal(first.p, second.p)
    np.testing.assert_array_equal(first.support, second.support)


def test_without_any_difference_few_pairs_pass():
    same = dict.fromkeys(("ctrl", "x", "y", "z"), 0.0)
    passed = {"p": [], "p_repeats": []}
    for seed in range(40):
        found = _compare(_cells(same, seed=seed), permutations=199, redraws=2)
        upper = np.triu_indices(len(found.conditions), 1)
        for key, all_of in passed.items():
            all_of += list(getattr(found, key)[upper] <= 0.05)
    # 240 pairs; those of one data set share conditions, hence the room above 5 %.
    assert np.mean(passed["p"]) < 0.11
    assert np.mean(passed["p_repeats"]) < 0.11


def test_the_reproducible_p_needs_three_repeats():
    found = _compare(_cells(repeats=2))
    upper = np.triu_indices(4, 1)
    assert np.isnan(found.p_repeats[upper]).all()
    assert np.isfinite(found.p[upper]).all()


def test_features_that_say_the_same_count_once():
    table = _cells()
    condition, repeat = (table[c].to_numpy(object) for c in ("condition", "repeat"))
    noise = np.random.default_rng(1).normal(size=len(table))
    values = np.column_stack([table["area"], table["size"], noise])
    z = scaled(values, condition, repeat, "ctrl")
    weights, groups = feature_weights(z, Tables({"": range(3)}, named=()))
    assert groups == 2
    np.testing.assert_allclose(weights, [0.25, 0.25, 0.5])
    # Two tables count the same, however many features each holds.
    weights, _ = feature_weights(z, Tables({"a": [0, 1], "b": [2]}, named=()))
    np.testing.assert_allclose(weights, [0.25, 0.25, 0.5])


def test_two_conditions_never_together_go_through_the_control_without_a_p():
    skip = {("far", 0), ("far", 1), ("near", 2), ("near", 3)}
    found = _compare(_cells(repeats=4, skip=skip))
    assert _at(found, "through", "near", "far") and not _at(found, "through", "ctrl", "far")
    assert np.isnan(_at(found, "p", "near", "far"))
    assert np.isnan(_at(found, "p_repeats", "near", "far"))
    assert _at(found, "distance", "near", "far") == pytest.approx(1.9, abs=0.3)


def test_a_condition_without_a_link_is_left_out_and_two_are_too_few():
    lone = {("near", r) for r in range(3)}
    table = _cells(repeats=4, skip=lone | {(c, 3) for c in ("ctrl", "far", "far2")})
    found = _compare(table)
    assert found.apart == ["near"]
    assert found.conditions == ["ctrl", "far", "far2"]
    assert _compare(_cells({"ctrl": 0.0, "far": 2.0})) is None


def test_without_a_control_the_spread_within_the_conditions_is_the_scale():
    found = _compare(_cells(), control=None)
    # The shift is 2 SD; mixing the fields of conditions this far apart gives about 0.45 SD.
    assert 1.3 < _at(found, "distance", "ctrl", "far") < 2.0


def test_missing_values_and_a_constant_feature_do_not_stop_it():
    table = _cells()
    table.loc[::7, "area"] = np.nan
    table["speed"] = 4.0
    found = _compare(table)
    assert found.features == 2
    assert np.isfinite(found.distance).all()


def test_the_furthest_conditions_are_kept_in_their_order():
    table = _cells()
    condition, repeat, field = (table[c].to_numpy(object) for c in ("condition", "repeat", "field"))
    z = scaled(table[["area", "size", "speed"]].to_numpy(float), condition, repeat, "ctrl")
    assert furthest(z, condition, field, ["near", "far", "far2"], 2) == ["far", "far2"]
    # A field without one feature counts with the others, and its missing value is no zero.
    z[(condition == "far") & (field == field[condition == "far"][0]), 0] = np.nan
    assert furthest(z, condition, field, ["near", "far", "far2"], 2) == ["far", "far2"]


def _page(folder, shifts, paired=True, **cells):
    table = _cells(shifts, fields=5, cells=8, **cells).rename(
        columns={"repeat": "biological_repeat", "field": "image_file"}
    )
    table["label_id"] = table.groupby("image_file").cumcount() + 1
    if paired:  # which repeats were made together
        table["repeat_group"] = table["biological_repeat"]
    fovs = table[["condition", "biological_repeat", "image_file"]].drop_duplicates()
    setup = Setup(
        readout="area",
        features=("area", "size", "speed"),
        control={"condition": "ctrl"},
        observation_unit="cell",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = report(table, fovs, setup=setup)
        page = html_report(result, table, fovs, folder)
    return page


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    return _page(tmp_path_factory.mktemp("similar"), SHIFTS)


def test_the_page_holds_the_question_its_figures_and_its_numbers(page):
    text = page.read_text()
    assert text.count(f"<h3>{overall.TEXT.similar_title}</h3>") == 1
    assert re.findall(r'class="viz sim" data-panel="(\w+)"', text) == [
        "distance", "p", "p_repeats"
    ]  # fmt: skip
    data = json.loads(re.search(r'id="similar-data">(.*?)</script>', text, re.DOTALL)[1])
    assert sorted(data["names"]) == sorted(SHIFTS)
    drawn = [[v is not None for v in row] for row in data["distance"]["z"]]
    assert drawn == np.tri(4, k=-1, dtype=bool).tolist()  # each pair once
    table = pd.read_csv(next(page.parent.rglob(CSV)))
    assert len(table) == 6 and table["distance_sd"].is_monotonic_increasing
    assert "Closest: " in text and "Furthest: " in text and "further apart than chance" in text


def test_the_heatmap_can_be_ordered_by_similarity(page):
    text = page.read_text()
    assert re.findall(r'data-value="(best|clustered)"', text) == ["best", "clustered"]
    data = json.loads(re.search(r'class="hm-data">(.*?)</script>', text, re.DOTALL)[1])
    assert sorted(data["rows"]) == list(range(len(data["features"])))
    # The control is a column of its own there, and every condition appears once.
    assert data["cols"].count(None) == 1
    assert sorted(c for c in data["cols"] if c is not None) == [0, 1, 2]
    # In the conditions' own order it is the first.
    assert data["best"] == [None, 0, 1, 2] and data["control"] == "ctrl"
    # Two features that copy each other stand together.
    order = [data["features"][i] for i in data["rows"]]
    assert abs(order.index("area") - order.index("size")) == 1


def test_two_conditions_get_no_section(tmp_path):
    text = _page(tmp_path, {"ctrl": 0.0, "far": 2.0}).read_text()
    assert overall.TEXT.similar_title not in text and overall.TEXT.answers["few fields"] not in text
    # The heatmap shows the control all the same, in both orders.
    data = json.loads(re.search(r'class="hm-data">(.*?)</script>', text, re.DOTALL)[1])
    assert data["best"] == data["cols"] == [None, 0] and data["control"] == "ctrl"


def test_repeats_that_cannot_be_paired_are_not_compared(tmp_path):
    text = _page(tmp_path, SHIFTS, paired=False).read_text()
    assert overall.TEXT.answers["unshared"] in text and overall.TEXT.similar_title in text
    assert 'id="similar-data"' not in text and not list(tmp_path.rglob(CSV))
    # The heatmap's legend gives this reason, not a lack of repeats: there are 3.
    legend = section("feature_legend").absent["not paired"]
    papers = [p for p in re.findall(r'<p class="paper">(.*?)</p>', text) if "full colour" in p]
    assert papers and all(legend in p and "fewer than" not in p for p in papers)


def test_a_distance_through_the_control_is_marked_in_the_figure_and_its_legend(
    tmp_path, page, monkeypatch
):
    figures = []
    drawn = _html_similar.similarity_figure
    monkeypatch.setattr(
        _html_similar, "similarity_figure", lambda *a: figures.append(drawn(*a)) or figures[-1]
    )
    skip = {("far", 0), ("far", 1), ("near", 2), ("near", 3)}
    text = _page(tmp_path, SHIFTS, repeats=4, skip=skip).read_text()
    marked = [t.get_text() for t in figures[0].findobj(Text) if "†" in t.get_text()]
    assert len(marked) == 1 and re.fullmatch(r"\d+\.\d\d†", marked[0])
    said = " †, the two conditions were never imaged in the same repeat; the distance was "
    said += "calculated through ctrl and can include a difference between the repeats. "
    assert said in text and said not in page.read_text()
