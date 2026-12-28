"""A difference is reproducible when both tests pass: the paired test across the repeats and the
cell-level screen (owner, 28 December 2026). The page, the text report and the plan apply that one
rule, with several features or one, so they never contradict each other."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from morphocoverage.sampling_unit.reading_text import condition_readings, readings_headline
from morphocoverage.sampling_unit.repeats_verdict import (
    CONFIRMED,
    NO_CANDIDATE,
    across_frame,
    candidate,
)
from morphocoverage.workflows import Setup, report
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
