"""A difference is reproducible when both tests pass: the paired test across the repeats and the
cell-level screen (owner, 28 December 2026). The page, the text report and the plan apply that one
rule, with several features or one, so they never contradict each other."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage.plots_pairwise import NO_SPREAD
from morphocoverage.sampling_unit.reading_text import condition_readings, readings_headline
from morphocoverage.sampling_unit.repeats_verdict import (
    CONFIRMED,
    NO_CANDIDATE,
    across_frame,
    candidate,
)
from morphocoverage.workflows import Setup, plots, report
from morphocoverage.workflows._families import reported
from morphocoverage.workflows._html_plan import _done

REPEATS, FIELDS, CELLS = 4, 5, 8


def _tables():
    """``small`` shifts ``area`` by 0.05 SD, almost the same in every repeat; ``large`` by 3 SD."""
    rng = np.random.default_rng(0)
    rows = []
    for repeat in range(REPEATS):
        for name, shift in (("ctl", 0.0), ("small", 0.05), ("large", 3.0)):
            values = rng.normal(size=(FIELDS * CELLS, 2))
            values -= values.mean(axis=0)  # the mean of each well is exact
            values[:, 0] += 20 + 0.3 * repeat + shift * (1 + 0.02 * repeat)
            for i, (area, length) in enumerate(values):
                field = f"{name}_{repeat}_{i // CELLS}"
                rows.append((name, f"r{repeat}", f"r{repeat}", field, area, 20 + length))
    keys = ["condition", "biological_repeat", "repeat_group", "position_id"]
    objects = pd.DataFrame(rows, columns=[*keys, "area", "length"])
    return objects, objects[keys].drop_duplicates(ignore_index=True)


@pytest.fixture(scope="module", params=[["area", "length"], ["area"]], ids=["several", "one"])
def result(request):
    setup = Setup(readout="area", features=request.param, control={"condition": "ctl"})
    return report(*_tables(), setup)


def test_every_part_of_the_report_gives_the_same_verdict(result):
    readings = condition_readings(result.results["contrast"]).set_index("condition")
    assert readings["verdict"].to_dict() == {"small": NO_CANDIDATE, "large": CONFIRMED}
    assert "does not tell it from the spread between the cells" in readings.at["small", "reading"]

    found = result.results
    frame = across_frame(found.get("discovery"), found["contrast"], "area")
    frame = frame.query("feature == 'area'").set_index("condition")
    assert (frame["p"] <= 0.05).all()  # the paired test alone would confirm both
    assert frame["confirmed"].to_dict() == {"small": False, "large": True}

    answers = result.results["answers"].table.query("feature == 'area'").set_index("condition")
    assert answers["candidate"].to_dict() == {"small": False, "large": True}
    assert (answers["result"] == "reproducible").to_dict() == {"small": False, "large": True}

    assert [name for _, (name, *_) in _done(result)] == ["large"]
    assert "small — reproducible" not in result.document.sections["conditions"]
    assert f"{NO_CANDIDATE}: small" in readings_headline(result.results["contrast"])


@pytest.mark.parametrize("features", [["area", "length"], ["area"]], ids=["several", "one"])
def test_with_a_very_small_repeat_the_candidate_reads_the_p_that_is_shown(features):
    # Nothing is balanced then: every part reads the test on every cell, and names the repeat.
    objects, fovs = _tables()
    small = objects["condition"].eq("large") & objects["biological_repeat"].eq("r0")
    objects = pd.concat([objects[~small], objects[small].groupby("position_id").head(1)[:3]])
    setup = Setup(readout="area", features=features, control={"condition": "ctl"})
    found = report(objects.reset_index(drop=True), fovs, setup).results
    ranking = found.get("discovery") or found["contrast"]
    shown = reported(ranking, "area")[("large", "ctl")]
    assert not shown["balanced"] and "repeat r0 of large has only 3" in shown["few_repeats"]
    assert candidate(found["contrast"].cells, "large") == (shown["p"] <= 0.05)
    answers = found["answers"].table.query("feature == 'area'").set_index("condition")
    assert answers.at["large", "candidate"] == (shown["p"] <= 0.05)
    frame = across_frame(found.get("discovery"), found["contrast"], "area").query(
        "feature == 'area'"
    )
    assert frame.set_index("condition").at["large", "d"] == shown["d"]


def test_a_screen_that_was_not_run_holds_nothing_back():
    row = {"condition": "a", "withheld": False, "chance_low": np.nan, "chance_high": np.nan}
    few = pd.DataFrame([row | {"too_few_values": True}])
    assert candidate(few, "a") is None and candidate(None, "a") is None
    # Run without a p (withheld or unresolved): no candidate, as in the discovery.
    assert candidate(pd.DataFrame([row | {"too_few_values": False}]), "a") is False


def test_the_plan_never_counts_a_change_that_is_no_candidate_as_done(result):
    small = result.results["contrast"]
    kept = small.repeats[small.repeats["condition"] == "small"]
    cells = small.cells[small.cells["condition"] == "small"]
    alone = SimpleNamespace(
        table=small.table[small.table["condition"] == "small"],
        settings=small.settings,
        repeats=kept,
        cells=cells,
    )
    only = SimpleNamespace(setup=result.setup, discovery=None, results={"contrast": alone})
    assert not _done(only)


@pytest.mark.parametrize("features", [["area", "length"], ["area"]], ids=["several", "one"])
def test_the_figure_of_doses_shows_the_numbers_of_the_table(features):
    # Doses are numbers in the table and text in the report's rows: the pair must still be found.
    objects, fovs = _tables()
    doses = {"ctl": 0, "small": 1, "large": 10}
    objects, fovs = (t.assign(condition=t["condition"].map(doses)) for t in (objects, fovs))
    kept = ~(objects["biological_repeat"].eq("r1") & (objects.index % 3 == 0))  # unbalanced
    objects = objects[kept].reset_index(drop=True)
    setup = Setup(readout="area", features=features, control={"condition": 0})
    found = report(objects, fovs, setup).results
    ranking = found.get("discovery") or found["contrast"]
    pairs = plots(objects, fovs, setup, features=["area"], ranking=ranking)["area"][0].pairwise
    rows = reported(ranking, "area", 0)
    for dose in (1, 10):
        pair = pairs[pairs["first"].isin([0, dose]) & pairs["second"].isin([0, dose])].iloc[0]
        row = rows[(dose, 0)]
        assert (abs(pair["d"]), pair["p"]) == (abs(row["d"]), row["p"])


def test_one_value_everywhere_is_said_with_one_feature_as_with_several():
    objects, fovs = _tables()
    objects.loc[objects["condition"].isin(["ctl", "small"]), "area"] = 0.0
    said = []
    for features in (["area", "length"], ["area"]):
        setup = Setup(
            readout="area", features=features, control={"condition": "ctl"}, normalize=None
        )
        found = report(objects, fovs, setup).results
        ranking = found.get("discovery") or found["contrast"]
        said.append(reported(ranking, "area")[("small", "ctl")]["status"])
    assert said == [NO_SPREAD, NO_SPREAD]
