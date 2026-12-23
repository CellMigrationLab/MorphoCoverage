"""The maps' Highlight control (#402): it names its values by columns that identify them, reads
what the points already carry, and comes before the script that asks it."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from morphocoverage.workflows import Setup, html_report, report
from morphocoverage.workflows._html_map_highlight import HIGHLIGHT_SCRIPT, highlight_columns

GROUPS = ["condition", "biological_repeat", "repeat_group", "technical_repeat", "image_file"]
WELL = ["condition", "biological_repeat", "technical_repeat"]


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """Two conditions in three repeats of two wells, the wells W1 and W2 in every repeat."""
    rng = np.random.default_rng(2)
    rows = [
        dict(zip(GROUPS, (c, r, r, w, f"{f}.tif"), strict=True))
        | {k: rng.normal(20, 2) for k in ("area", "speed", "aspect")}
        for c in ("ctrl", "drug")
        for r in ("R1", "R2", "R3")
        for w in ("W1", "W2")
        for f in range(2)
        for _ in range(4)
    ]
    objects = pd.DataFrame(rows)
    fovs = objects[GROUPS].drop_duplicates()
    setup = Setup(
        readout="area",
        features=("area", "speed", "aspect"),
        control={"condition": "ctrl"},
        observation_unit="cell",
        n_jobs=1,
    )
    folder = tmp_path_factory.mktemp("page")
    return html_report(report(objects, fovs, setup), objects, fovs, folder).read_text("utf-8")


def test_the_page_offers_the_control_and_defines_it_before_it_is_asked(page):
    assert page.count('<select class="highlight-by">') == 1
    assert page.index("window.mcHighlight = function") < page.index("window.mcHighlight(viz")


def test_every_value_is_named_from_what_the_points_carry(page):
    """Well W1 of every condition and repeat is a well of its own."""
    data = json.loads(re.search(r'id="embedding-data">(.*?)</script>', page).group(1))
    assert data["highlight"]["technical_repeat"] == WELL
    for set_ in (m for view in data["sets"].values() for m in view.values()):
        at = [set_["field_cols"].index(c) for c in WELL]
        keys = [json.loads(field[-1]) for field in set_["fields"]]
        assert len({json.dumps([key[i] for i in at]) for key in keys}) == 12
        assert len(set_["fov"]) == len(set_["x"]) and max(set_["fov"]) < len(keys)


def test_a_repeat_is_named_with_its_condition_when_none_is_shared():
    assert highlight_columns(True)["biological_repeat"] == ["biological_repeat"]
    assert highlight_columns(False)["biological_repeat"] == ["condition", "biological_repeat"]


def test_the_control_changes_how_strongly_points_are_drawn_and_nothing_else():
    assert "opacity" in HIGHLIGHT_SCRIPT
    for changed in ("set.x", "set.y", "set.cond =", "Plotly."):
        assert changed not in HIGHLIGHT_SCRIPT
