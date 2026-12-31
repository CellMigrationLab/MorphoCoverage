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


@needs_node
def test_the_page_reads_back_every_observation():
    data = _data(pack.MERGE_ABOVE + 1)
    read = _node(
        pack.PACK_SCRIPT + "await window.mcUnpack(given); console.log(JSON.stringify(given.sets));",
        pack.packed(data),
    )
    own, back = data["sets"]["raw"]["T"]["PCA"], read["raw"]["T"]["PCA"]
    assert read["raw"]["T"]["UMAP"] is None
    for name in ("cond", "pop", "lid", "labels", "fov", "fields", "field_cols", "xlabel"):
        assert back[name] == own[name], name
    np.testing.assert_allclose(back["x"], own["x"], atol=1e-4)
    assert [v is None for v in back["z"]["area"]] == [v is None for v in own["z"]["area"]]
    known = [(a, b) for a, b in zip(back["z"]["area"], own["z"]["area"], strict=True) if b]
    np.testing.assert_allclose(*zip(*known, strict=True), atol=1e-3)
    assert back["z"]["none"] == own["z"]["none"] and back["z"]["same"] == own["z"]["same"]


QUANTILE = """function quantile(s, q) { const k = (s.length - 1) * q, l = Math.floor(k);
  return s[l] + (k - l) * ((s[l + 1] ?? s[l]) - s[l]); }"""


@needs_node
def test_near_dots_are_merged_and_every_observation_counted_once():
    given = {"x": [0.1, 0.2, 50, 50.1, 99], "y": [0.1, 0.1, 50, 50, 99]}
    script = f"""{QUANTILE}{MERGE_SCRIPT}
      const frame = {{ x: [0, 100], y: [0, 100], across: 700, down: 700 }};
      const index = [0, 1, 2, 3, 4], near = mergeDots(given, index, frame);
      const zoomed = mergeDots(given, index, {{ ...frame, x: [0, 1], y: [0, 1] }});
      const marker = {{ size: 6, color: [1, 3, null, 5, 7], opacity: [0.1, 1, 0.1, 0.1, 1] }};
      console.log(JSON.stringify({{ near, zoomed: zoomed.length, marker: mergedMarker(marker, near),
        plain: mergedMarker({{ size: 6, color: 'red', opacity: 0.5 }}, near) }}));"""
    found = _node(script, given)
    assert [dot["all"] for dot in found["near"]] == [[0, 1], [2, 3], [4]]
    assert found["near"][0]["x"] == pytest.approx(0.15)
    assert found["zoomed"] == 5  # at a larger scale each stands alone
    assert found["marker"]["color"] == [2, 5, 7]  # the median, a missing value left out
    assert found["marker"]["opacity"] == [1, 0.1, 1]  # a highlighted observation is never hidden
    small, _, alone = found["marker"]["size"]
    assert small > alone
    assert found["plain"]["color"] == "red" and found["plain"]["opacity"] == 0.5


@needs_node
def test_the_page_script_is_read_by_a_browser_engine():
    subprocess.run([NODE, "--check", "-"], input=PLOTLY_SCRIPT, text=True, encoding="utf-8",
                   check=True, capture_output=True)  # fmt: skip


def test_a_umap_reads_every_observation_of_a_usual_dataset():
    assert MAX_POINTS == 200_000
