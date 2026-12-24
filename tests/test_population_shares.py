"""``population_shares``: the shares per condition, the report's tests, the figure (#796)."""

from __future__ import annotations

import pandas as pd
import pytest
from _helpers_rare_fingerprint import PLAIN, _screen, _screen_report, _setup

from morphocoverage.workflows import population_shares


@pytest.fixture(scope="module")
def shares():
    objects, fovs = _screen()
    return population_shares(objects, fovs, _setup(**PLAIN))


def test_the_groups_and_their_tests_are_the_reports(shares):
    reported = _screen_report(**PLAIN)[3].results["populations"]
    pd.testing.assert_series_equal(shares.labels, reported.populations.labels)
    pd.testing.assert_frame_equal(shares.tests, reported.enrichment)


def test_the_table_counts_each_group_in_each_condition_and_repeat(shares):
    objects, _ = _screen()
    assert shares.groups == ["G1"] and len(shares.table) == 9
    counted = objects.assign(inside=shares.labels.eq("G1"))
    counted = counted.groupby(["condition", "biological_repeat"])["inside"].agg(["size", "sum"])
    for row in shares.table.itertuples():
        size, inside = counted.loc[(row.condition, row.biological_repeat)]
        assert (row.observations, row.in_group) == (size, inside)
        assert row.share == pytest.approx(inside / size)
    assert shares.table["condition"].iloc[0] == "siCTRL"  # the control first


def test_the_figure_draws_every_repeat_and_calls_the_test_exploratory(shares):
    figure = shares.figure()
    (panel,) = figure.axes
    assert sum(len(c.get_offsets()) for c in panel.collections) == 9
    legend = " ".join(figure.legend_artist.get_text().split())
    assert "one biological repeat" in legend and "(exploratory: paired t-test" in legend
    assert "n = 3 biological repeats, Benjamini-Hochberg over 2 tests" in legend


def test_a_table_without_fields_or_repeats_gets_its_shares_and_no_test():
    objects, _ = _screen()
    bare = objects.drop(
        columns=["biological_repeat", "repeat_group", "technical_repeat", "image_file"],
        errors="ignore",
    )
    found = population_shares(bare.drop(columns="label_id"), None, _setup(**PLAIN))
    assert set(found.table["biological_repeat"]) == {"single"} and len(found.table) == 3
    assert found.tests["p_paired"].isna().all()
    legend = " ".join(found.figure().legend_artist.get_text().split())
    assert "all the cells of the condition" in legend and "Not tested" in legend


def test_repeats_that_each_hold_one_condition_are_drawn_and_not_tested():
    objects, fovs = _screen()
    for table in (objects, fovs):
        own = table["condition"] + "_" + table["biological_repeat"]
        table["biological_repeat"] = table["repeat_group"] = own
    found = population_shares(objects, fovs, _setup(**PLAIN))
    assert not len(found.tests) and "no biological repeat holds" in found.settings["not_tested"]
    assert len(found.table) == 9


def test_the_files_are_saved(tmp_path):
    objects, fovs = _screen()
    found = population_shares(objects, fovs, _setup(**PLAIN), folder=tmp_path / "shares")
    names = {p.name for p in (tmp_path / "shares").iterdir()}
    assert names == {"population_shares.png", "population_shares.csv", "population_tests.csv"}
    saved = pd.read_csv(tmp_path / "shares" / "population_shares.csv")
    assert list(saved["in_group"]) == list(found.table["in_group"])


def test_one_feature_is_refused():
    objects, fovs = _screen()
    with pytest.raises(ValueError, match="at least 2 declared features"):
        population_shares(objects, fovs, _setup(**{**PLAIN, "features": ["area"]}))
