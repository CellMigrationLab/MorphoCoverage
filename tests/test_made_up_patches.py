"""The made-up patch table and its FOV table (data/morphobricks) through the command users run:
the whole route from a table with the columns fiberfeatures writes to the report. What
fiberfeatures itself writes is tested in test_fiberfeatures_exports.py."""

import json
import runpy
import shutil
from pathlib import Path

import pandas as pd
import pytest

from morphocoverage.workflows.cli import main

FOLDER = Path(__file__).resolve().parents[1] / "data" / "morphobricks"
NAMES = ("made_up_patches.csv", "made_up_fovs.csv", "made_up_settings.toml")


def test_the_files_are_what_their_script_writes():
    patches, images = runpy.run_path(str(FOLDER / "make_made_up.py"))["tables"]()
    for table, name in ((patches, NAMES[0]), (images, NAMES[1])):
        # Numbers as read: the last digit of a draw is the machine's own.
        written = pd.read_csv(FOLDER / name)
        pd.testing.assert_frame_equal(table, written, check_dtype=False)
    assert list(patches.columns) == list(pd.read_csv(FOLDER / "fiberfeatures_patches.csv").columns)


@pytest.mark.slow
def test_the_example_is_checked_and_reported_by_the_command(tmp_path, capsys):
    for name in NAMES:
        shutil.copy(FOLDER / name, tmp_path / name)
    table, settings = str(tmp_path / NAMES[0]), str(tmp_path / NAMES[2])
    assert main(["check", table, "--settings", settings]) == 0
    assert main(["run", table, "--settings", settings]) == 0
    capsys.readouterr()
    output = tmp_path / "made_up_patches__morphocoverage"
    short = (output / "report_short.txt").read_text(encoding="utf-8")
    # The image without a patch counts as imaged, and is known from the FOV table only.
    assert short.startswith("Microscopist's report — 92 patches in 24 fields")
    assert "1 without patches" in short
    # The difference built in is found. No p is corrected for the number of tests (owner, 28
    # December 2026), so one of the four features without a difference passes by chance.
    assert (
        "2 of 5 features reproducible across repeats (nematic_order and entropy_mean)"
        in " ".join(short.split())
    )
    # A reader of the report alone sees that the data are made up, in every text and the page.
    for name in ("report_short.txt", "report_full.txt", "report.html"):
        text = (output / name).read_text(encoding="utf-8")
        assert "made_up_control" in text and "made_up_treated" in text
    assert json.loads((output / "morphobricks_entry.json").read_text(encoding="utf-8"))
