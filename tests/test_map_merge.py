"""Large maps: every observation packed small in the page, and near dots of one condition merged."""

from __future__ import annotations

import base64
import copy
import gzip
import json
import shutil
import subprocess

import numpy as np
import pytest

from morphocoverage.embedding import MAX_POINTS
from morphocoverage.workflows import _html_map_pack as pack
from morphocoverage.workflows._guided_runtime import rough_runtime
from morphocoverage.workflows._html_map_merge import MERGE_SCRIPT
from morphocoverage.workflows._html_plotly_script import PLOTLY_SCRIPT

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="runs the page's script with node")


def _one_map(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    z = [None if i % 7 == 0 else round(float(v), 2) for i, v in enumerate(rng.normal(size=n))]
    return {
        "x": [round(float(v), 4) for v in rng.normal(size=n)],
        "y": [round(float(v), 4) for v in rng.normal(size=n)],
        "cond": [i % 2 for i in range(n)],
        "pop": [i % 3 - 1 for i in range(n)],
        "lid": [70_000 + i for i in range(n)],
        "labels": [f"µ <field> {i % 5}" for i in range(n)],
        "fov": [i % 300 for i in range(n)],
        "z": {"area": z, "none": [None] * n, "same": [1.5] * n},
        "fields": [["ctrl", str(i)] for i in range(300)],
        "field_cols": ["condition", "position_id"],
        "xlabel": "PC1",
    }


def _data(n: int) -> dict:
    return {"sets": {"raw": {"T": {"PCA": _one_map(n), "UMAP": None}}}, "merge_above": 5000}


def _node(script: str, given: object) -> object:
    """What ``script`` prints as JSON, ``given`` being its ``given``."""
    code = f"""let text = ''; process.stdin.on('data', d => text += d).on('end', async () => {{
      const window = globalThis, given = JSON.parse(text);
      {script} }});"""
    done = subprocess.run(
        [NODE, "-e", code],
        input=json.dumps(given),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(done.stdout)


def test_a_map_of_few_observations_is_written_as_before():
    data = _data(pack.MERGE_ABOVE)
    assert pack.packed(data) is data
    assert not pack.merged(json.dumps(data, separators=(",", ":")))


def test_a_large_map_is_packed_smaller_and_the_columns_it_shares_once():
    data = _data(pack.MERGE_ABOVE + 1)
    data["sets"]["raw"]["T"]["UMAP"] = {**_one_map(pack.MERGE_ABOVE + 1), "x": [0.5] * 5001}
    before = copy.deepcopy(data)
    small = pack.packed(data)
    assert data == before  # what was given is left as it was
    assert len(json.dumps(small)) < len(json.dumps(data)) / 4
    pca, umap = small["sets"]["raw"]["T"]["PCA"], small["sets"]["raw"]["T"]["UMAP"]
    assert pca["labels"] == umap["labels"] and pca["x"] != umap["x"]
    assert pca["fields"] == before["sets"]["raw"]["T"]["PCA"]["fields"]
    assert gzip.decompress(base64.b64decode(small["block"]))
    assert pack.merged(json.dumps(small, separators=(",", ":")))


def _read_back(data: dict) -> dict:
    """The maps as the page's own script has them."""
    script = "await window.mcUnpack(given); console.log(JSON.stringify(given.sets));"
    return _node(pack.PACK_SCRIPT + script, pack.packed(data))


@needs_node
def test_the_page_reads_back_every_value_exactly():
    data = _data(pack.MERGE_ABOVE + 1)
    held = data["sets"]["raw"]["T"]["PCA"]
    held["x"][7] = 5000.1234  # far from the others: they keep their decimals
    held["obs"] = [None if i % 11 == 0 else f"row {i}" for i in range(len(held["x"]))]
    held["lab"] = [i % 4 == 0 for i in range(len(held["x"]))]
    assert _read_back(data) == data["sets"]


def _columns(n: int) -> dict[str, list]:
    """Columns of every sort the maps hold, and ones that numbers alone do not."""
    rng = np.random.default_rng(0)
    return {
        "positions": [round(float(v), 4) for v in rng.normal(size=n) * 1000],
        "values": [
            None if i % 7 == 0 else round(float(v), 2) for i, v in enumerate(rng.normal(size=n))
        ],
        "ids": [int(v) for v in rng.integers(0, 2**40, n)],
        "ids past a float": [2**53 + int(v) for v in rng.integers(0, 9, n)],
        "far apart": [i * 2**33 for i in range(n)],
        "unrounded": [float(v) for v in rng.normal(size=n)],
        "missing": [None] * n,
        "not a number": [float("nan"), *[1.5] * (n - 1)],
        "true": [i % 2 == 0 for i in range(n)],
        "mixed": [(1, True, None, "x", 2.5)[i % 5] for i in range(n)],
    }


@pytest.mark.parametrize("name", _columns(5))
def test_a_column_is_written_the_same_all_at_once_and_one_by_one(name, monkeypatch):
    values, written = _columns(50)[name], []
    for slow in (False, True):
        if slow:
            monkeypatch.setattr(pack, "_array_parts", lambda _: None)
        block = pack._Block()
        written.append((repr(pack._column(values, block)), block.parts))
    assert written[0] == written[1]


@needs_node
def test_a_missing_label_id_leaves_the_others_exact():
    """They were rounded as measurements are: label 2 was saved as 1.99165."""
    data = _data(pack.MERGE_ABOVE + 1)
    data["sets"]["raw"]["T"]["PCA"]["lid"] = [None, *range(70_037, 70_037 + pack.MERGE_ABOVE)]
    assert _read_back(data) == data["sets"]


@needs_node
@pytest.mark.parametrize("longer_first", [True, False])
def test_two_maps_of_nearly_the_same_length_keep_their_own_columns(longer_first):
    lengths = sorted((5002, 5004), reverse=longer_first)
    maps = {f"T{n}": {"PCA": {**_one_map(n), "pop": [0] * n}} for n in lengths}
    assert _read_back({"sets": maps}) == maps


@needs_node
def test_a_small_map_beside_a_large_one_keeps_what_is_not_a_column():
    small = {**_one_map(3), "arrows": [["a", 1, 2], ["b", 1, 2], ["c", 1, 2]]}
    maps = {"large": {"PCA": _one_map(5001)}, "small": {"PCA": small}}
    assert _read_back({"sets": maps}) == maps


MADE = {
    "x": [0.1, 0.2, 50, 50.1, 99, 0.1],
    "y": [0.1, 0.1, 50, 50, 99, 0.1],
    "cond": [0, 0, 0, 0, 0, 1],
}


@needs_node
def test_a_map_that_shows_a_part_says_so_with_its_numbers():
    words = "{n} of {all}, at least {least}."
    script = MERGE_SCRIPT + "console.log(JSON.stringify(given.map(s => partShown(...s))));"
    part = {"x": [0] * 1200, "all": 5000, "least": 1000}
    said = _node(script, [[part, words], [{"x": [0] * 1200}, words]])
    assert said == ["1,200 of 5,000, at least 1,000. ", ""]


@needs_node
def test_near_dots_of_one_condition_are_merged_and_every_observation_counted_once():
    script = f"""{MERGE_SCRIPT}
      const frame = {{ x: [0, 100], y: [0, 100], across: 700, down: 700 }};
      const index = [0, 1, 2, 3, 4, 5], near = mergeDots(given, index, frame, null);
      const zoomed = mergeDots(given, index, {{ ...frame, across: 7e5, down: 7e5 }}, null);
      const lit = mergeDots(given, index, frame, [false, true, false, false, false, false]);
      const marker = {{ size: 6, color: [1, 3, null, 5, 7, 9] }};
      console.log(JSON.stringify({{ near, zoomed: zoomed.length, lit: lit.map(d => d.all),
        marker: mergedMarker(marker, near),
        plain: mergedMarker({{ size: 6, color: 'red', opacity: 0.5 }}, near) }}));"""
    found = _node(script, MADE)
    assert [dot["all"] for dot in found["near"]] == [[0, 1], [2, 3], [4], [5]]
    assert found["near"][0]["x"] == pytest.approx(0.15)
    assert found["zoomed"] == 6  # at a larger scale each stands alone
    # One highlighted observation is a dot of its own, over the others.
    assert found["lit"] == [[0], [2, 3], [4], [5], [1]]
    assert found["marker"]["color"] == [2, 5, 7, 9]  # the median, a missing value left out
    # Alone, an observation is as large as on a small map, and without an outline of its own.
    assert found["marker"]["size"][0] > found["marker"]["size"][2] == 6
    assert found["marker"]["line"] == {"width": 0}
    assert found["plain"]["color"] == "red" and found["plain"]["opacity"] == 0.5


@needs_node
def test_only_the_observations_near_the_view_are_made_into_dots():
    script = f"""{MERGE_SCRIPT}
      const frame = {{ x: [0, 1], y: [0, 1], across: 700, down: 700 }};
      const away = {{ ...frame, x: [200, 201] }}, index = [0, 1, 2, 3, 4, 5];
      const held = at => mergeDots(given, index, at, null).map(d => d.all);
      console.log(JSON.stringify([held(frame), held(away), mergeDots(given, [], away, null)]));"""
    # Away from all of them one is kept, so its condition stays in the legend.
    assert _node(script, MADE) == [[[0], [1], [5]], [[0]], []]


@needs_node
def test_a_line_drawn_through_a_dot_takes_only_the_observations_inside_it():
    script = f"""{MERGE_SCRIPT}
      const around = shapes => drawnAround(given, shapes);
      const path = 'M0,0L0.15,0L0.15,1L0,1Z', whole = 'M-1,-1L100,-1L100,100L-1,100Z';
      console.log(JSON.stringify([around([{{ type: 'path', path }}]),
        around([{{ type: 'rect', x0: 49, x1: 50.05, y0: 60, y1: 40 }}]),
        around([{{ type: 'path', path: whole + 'M40,40L60,40L60,60L40,60Z' }}]),
        around([{{ type: 'path', path }}, {{ type: 'path', path }}]), around(undefined)]));"""
    assert _node(script, MADE) == [[0, 5], [2], [0, 1, 4, 5], [0, 5], []]


@needs_node
def test_a_condition_hidden_in_the_legend_stays_hidden_when_the_map_is_drawn_again():
    script = f"""{MERGE_SCRIPT}
      keepVisible(given.now, given.was); console.log(JSON.stringify(given.now));"""
    was = [
        {"meta": {"condition": 0}, "name": "a (5)", "visible": "legendonly"},
        {"name": "ring", "visible": True},
    ]
    now = [
        {"meta": {"condition": 0}, "name": "a (5)"},
        {"meta": {"condition": 1}, "name": "b"},
        {"name": "ring", "visible": "legendonly"},
    ]
    found = _node(script, {"now": now, "was": was})
    assert [trace.get("visible") for trace in found] == ["legendonly", None, True]


@needs_node
def test_the_page_script_is_read_by_a_browser_engine():
    subprocess.run([NODE, "--check", "-"], input=PLOTLY_SCRIPT, text=True, encoding="utf-8",
                   check=True, capture_output=True)  # fmt: skip


def test_the_estimate_of_the_run_time_counts_the_observations():
    assert rough_runtime(10, 2, observations=5000) == rough_runtime(10, 2)
    more = rough_runtime(10, 2, observations=100_000) - rough_runtime(10, 2)
    assert 2 * 60 < more < 4 * 60
    most = rough_runtime(10, 2, observations=MAX_POINTS)
    assert rough_runtime(10, 2, observations=10 * MAX_POINTS) == most
