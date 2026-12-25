"""A real fiberfeatures output with its FOV table through ``morphocoverage check`` and ``run``
(Spec ADR 0007 T13, #690).

``tests/fiberfeatures_exports`` (its README) holds what fiberfeatures wrote for 18 drawn
images. The numbers below are worked out by hand from what was drawn: every cell of a field is
a square of one side, so ``roi_area_px`` is that side squared.

- 18 images; one failed (``treated/rep3/f2``), so the FOV table holds 17 fields, one of them
  (``ctrl/rep2/f2``) without a cell;
- cells per condition and repeat: ``ctrl`` 6, 3, 5 and ``treated`` 6, 4, 4, 28 in all.
"""

import base64
import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from morphocoverage import settings as mcs
from morphocoverage.workflows.cli import main

FOLDER = Path(__file__).parent / "fiberfeatures_exports" / "cells"
KEY = ["condition", "biological_repeat", "technical_repeat", "position_id"]
REPEATS = ("rep1", "rep2", "rep3")
FAILED = ("treated", "rep3", "single", "f2")
EMPTY = ("ctrl", "rep2", "single", "f2")
# Each field's cells as drawn: (number of cells, side in pixels), fields f0, f1, f2.
DRAWN = {
    ("ctrl", "rep1"): [(2, 20), (1, 24), (3, 28)],
    ("ctrl", "rep2"): [(1, 20), (2, 24), (0, 0)],
    ("ctrl", "rep3"): [(3, 20), (1, 24), (1, 28)],
    ("treated", "rep1"): [(2, 28), (1, 32), (3, 24)],
    ("treated", "rep2"): [(1, 28), (2, 32), (1, 24)],
    ("treated", "rep3"): [(3, 28), (1, 32)],
}
SETTINGS = {
    "entry": {
        "aim": "population",
        "features": ["roi_area_px", "nematic_order"],
        "readout": "roi_area_px",
        "observation_unit": "cell",
        "control": {"condition": "ctrl"},
        "fovs": "fovs.csv",
        "select": {"channel_id": "ACTIN"},
    }
}


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(FOLDER / name)


def _keys(table: pd.DataFrame) -> list[tuple]:
    return list(table[KEY].itertuples(index=False, name=None))


def test_the_tables_are_those_fiberfeatures_wrote_and_hold_no_local_path():
    record = json.loads((FOLDER / "morphobricks_entry.json").read_text(encoding="utf-8"))
    for name in ("features.csv", "patches.csv", "status.csv", "fovs.csv"):
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == record["outputs"][name]
    assert record["execution"]["failed_images"] == ["treated/rep3/f2.tif"]
    provenance = json.loads((FOLDER / "provenance.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", provenance["fiberfeatures_commit"])
    for path in FOLDER.iterdir():
        assert not re.search(r"/home/|/Users/|/tmp/", path.read_text(encoding="utf-8")), path


def test_the_fov_table_agrees_with_the_feature_and_status_tables():
    features, fovs, status = _table("features.csv"), _table("fovs.csv"), _table("status.csv")
    # Every image but the failed one is a field, the field without cells included.
    assert len(status) == 18 and len(fovs) == 17 == len(set(_keys(fovs)))
    assert set(_keys(status)) - set(_keys(fovs)) == {FAILED}
    assert status.loc[status["status"] == "failed", KEY].values.tolist() == [list(FAILED)]
    assert status.loc[status["status"] == "valid_empty", KEY].values.tolist() == [list(EMPTY)]
    assert set(_keys(fovs)) - set(_keys(features)) == {EMPTY}
    assert set(_keys(features)) <= set(_keys(fovs))
    # Each field holds the cells drawn in it, of the area drawn.
    found = {key: sorted(cells["roi_area_px"]) for key, cells in features.groupby(KEY)}
    for (condition, repeat), fields in DRAWN.items():
        for number, (cells, side) in enumerate(fields):
            key = (condition, repeat, "single", f"f{number}")
            assert found.get(key, []) == [side**2] * cells, key


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """A copy of the output, checked and reported by the command line, once."""
    root = tmp_path_factory.mktemp("fiberfeatures")
    folder = Path(shutil.copytree(FOLDER, root / "features"))
    settings = str(mcs.save_settings(SETTINGS, root / "settings.toml"))
    table = str(folder / "features.csv")
    # The folder holds fiberfeatures' run record, so check and run refuse the default place
    # inside it (ENTRY_OUTPUT_PLACE): the output is given its own.
    output = root / "report"
    assert main(["run", table, "--settings", settings, "--output", str(output)]) == 0
    return table, settings, output


@pytest.mark.slow
def test_check_takes_it_and_names_the_field_without_cells(ran, capsys):
    table, settings, output = ran
    capsys.readouterr()
    other = str(output.with_name("checked"))  # outside the output folder, as for the run
    assert main(["check", table, "--settings", settings, "--output", other]) == 0
    check = json.loads(capsys.readouterr().out)["check"]
    assert check["ok"]
    assert "28 observations (cell); 17 rows in the FOV table." in check["understood"]
    (warning,) = check["problems"]
    assert warning["code"] == "fields_without_observations"
    assert "condition='ctrl', biological_repeat='rep2'" in warning["where"]
    assert "position_id='f2'" in warning["where"]


@pytest.mark.slow
def test_the_report_counts_every_acquired_field(ran):
    _, _, output = ran
    record = json.loads((output / "morphobricks_entry.json").read_text(encoding="utf-8"))
    assert record["run_folder"]["input_kind"] == "feature_table"
    assert record["run_folder"]["fovs_from_observations"] is False
    short = (output / "report_short.txt").read_text(encoding="utf-8")
    assert short.startswith("Microscopist's report — 28 cells in 17 fields")
    full = (output / "report_full.txt").read_text(encoding="utf-8")
    assert "28 cells in 17 acquired fields, 1 of them without cells" in " ".join(full.split())
    # Fields, fields without cells and cells of each condition and repeat: the failed image is
    # not a field, the field without cells is one.
    rows = {
        (c, r): tuple(map(int, numbers))
        for c, r, *numbers in re.findall(
            r"^\s+(ctrl|treated)\s+(rep\d)\s+(\d+)\s+(\d+)\s+(\d+)\s+1$", full, re.MULTILINE
        )
    }
    assert rows == {
        key: (len(fields), sum(n == 0 for n, _ in fields), sum(n for n, _ in fields))
        for key, fields in DRAWN.items()
    }


@pytest.mark.slow
def test_the_area_comparison_matches_the_hand_calculation(ran):
    _, _, output = ran
    page = (output / "report.html").read_text(encoding="utf-8")
    files = json.loads(re.search(r'id="files-data">(.*?)</script>', page).group(1))
    result = pd.read_csv(io.BytesIO(base64.b64decode(files["feature_discovery.csv"][1])))
    area = result.set_index("feature").loc["roi_area_px"]
    assert (area["observations"], area["control_observations"], area["repeats"]) == (14, 14, 3)
    assert (area["higher"], area["lower"]) == (3, 0)
    # Cell means per repeat (cells are individuals), treated over its repeat's control.
    ctrl = np.array([3728 / 6, 1552 / 3, 2560 / 5])
    treated = np.array([4320 / 6, 3408 / 4, 3376 / 4])
    changes = treated / ctrl
    assert area["change"] == pytest.approx(np.prod(changes) ** (1 / 3))  # 1.4653
    assert area["repeat_contrasts"] == "; ".join(
        f"{repeat}: {change:.3f}" for repeat, change in zip(REPEATS, changes, strict=True)
    )
    # The smallest d of a repeat, rep1's: pooled SD of its 6 and 6 cells.
    first = [400, 400, 576, 784, 784, 784], [784, 784, 1024, 576, 576, 576]
    pooled = np.sqrt(np.mean([np.var(cells, ddof=1) for cells in first]))
    d = (np.mean(first[1]) - np.mean(first[0])) / pooled  # 0.533
    assert area["d_repeat_min"] == pytest.approx(d)
