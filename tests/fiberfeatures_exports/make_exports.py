"""Write the golden fiberfeatures output of drawn images (#690).

Not run by the test suite: it needs a fiberfeatures checkout and an environment holding its
pinned dependencies. It draws 18 images (two conditions, three biological repeats, three fields
each) with one mask of square cells per image, runs ``morphobricks-preprocessing`` and then
``fiberfeatures run`` (processor only, CSV tables) through their command lines, and keeps the
four tables and the run's record. Every cell holds drawn fibres: crossed in ``ctrl``, aligned in
``treated``. The field ``ctrl/rep2/f2`` has no cell and no fibre; the image ``treated/rep3/f2``
is all NaN, so its measurement fails. No image comes from a microscope.

Usage, in that environment::

    python -I <this file> --fiberfeatures <clean checkout> --out <here>

The only change made to what fiberfeatures wrote: the temporary folder's path in the record is
replaced by ``<run>``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import tifffile

# The side in pixels of each cell of each field: all the cells of a field are equal, so a
# field's mean cell area is its side squared.
SIDES = {
    "ctrl": {
        "rep1": [[20, 20], [24], [28, 28, 28]],
        "rep2": [[20], [24, 24], []],
        "rep3": [[20, 20, 20], [24], [28]],
    },
    "treated": {
        "rep1": [[28, 28], [32], [24, 24, 24]],
        "rep2": [[28], [32, 32], [24]],
        "rep3": [[28, 28, 28], [32], [24]],
    },
}
FAILING = ("treated", "rep3", 2)
CORNERS = ((8, 8), (8, 52), (52, 8))
TABLES = ("features.csv", "patches.csv", "status.csv", "fovs.csv")
RECORD = "morphobricks_entry.json"
# The choices the settings template leaves open; every other value is the template's.
CHOICES = {
    "channel_ids": '["ACTIN"]',
    "analysis_mode": '"cellular"',
    "objects_mask": '"Cells"',
    "patches": '"none"',
    "sample_id_from": '"fov"',
    "format": '"csv"',
    "inspection": '"none"',
}


def draw(experiment: Path, masks: Path) -> None:
    """One 96 x 96 float image and one label mask per field."""
    rng = np.random.default_rng(690)
    for condition, repeats in SIDES.items():
        for repeat, fields in repeats.items():
            for number, sides in enumerate(fields):
                image = rng.normal(0.1, 0.01, (96, 96)).astype(np.float32)
                labels = np.zeros((96, 96), np.uint16)
                for label, (side, (y, x)) in enumerate(
                    zip(sides, CORNERS[: len(sides)], strict=True), start=1
                ):
                    labels[y : y + side, x : x + side] = label
                    cell = image[y : y + side, x : x + side]
                    cell[2::5, :] += 0.8
                    if condition == "ctrl":  # the right half's fibres run the other way
                        half = side // 2
                        cell[:, half:] = rng.normal(0.1, 0.01, (side, side - half))
                        cell[:, half + 2 :: 5] += 0.8
                if (condition, repeat, number) == FAILING:
                    image[:] = np.nan
                for root, array in ((experiment, image), (masks, labels)):
                    path = root / condition / repeat / f"f{number}.tif"
                    path = path if root == experiment else root / "Cells" / path.relative_to(root)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tifffile.imwrite(
                        path,
                        array,
                        ome=True,
                        photometric="minisblack",
                        metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5},
                    )


def filled(template: str) -> str:
    """The settings template with its choices made; an open choice the run does not use is
    left out."""
    lines = []
    for line in template.splitlines():
        key = line.partition(" = ")[0]
        if key in CHOICES:
            line = f"{key} = {CHOICES[key]}"
        elif line.startswith('# device = "cuda"'):
            line = 'device = "cpu"'
        elif not line.startswith("#") and "<CHOOSE" in line:
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def main() -> int:
    """Draw, preprocess, measure and copy the tables and the record to ``--out``/cells."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--fiberfeatures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.fiberfeatures.resolve()

    def git(*command: str) -> str:
        return subprocess.run(
            ["git", "-C", str(checkout), *command], capture_output=True, text=True, check=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the fiberfeatures checkout has local changes")
    commit = git("rev-parse", "HEAD")
    version = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    env = dict(os.environ, PYTHONPATH=str(checkout / "src"), CUDA_VISIBLE_DEVICES="")

    def command(name: str, *arguments: str, expected: int = 0) -> None:
        program = str(Path(sys.executable).with_name(name))
        status = subprocess.run([program, *arguments], env=env, check=False).returncode
        if status != expected:
            raise SystemExit(f"{name} {arguments[0]} exited {status}, not {expected}")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        experiment, masks, run = root / "experiment", root / "masks", root / "preprocessing"
        draw(experiment, masks)
        preprocessing = "morphobricks-preprocessing"
        command(
            preprocessing, "describe", str(experiment), "--output", str(run),
            "--channels", "ACTIN", "--image-type", "channels", "--accept-ids", "--comparable",
            "--confirmed-on", "2026-12-25", "--missing-as-singleton", "--publish",
        )  # fmt: skip
        inputs = (str(experiment), "--output", str(run), "--masks", str(masks))
        # The first run stops at the undeclared mask, and writes what declare-masks reads.
        command(preprocessing, "run", *inputs, "--missing-as-singleton", expected=1)
        command(preprocessing, "declare-masks", "--output", str(run), "--type", "Cells=instances")
        command(preprocessing, "run", *inputs, "--missing-as-singleton")
        command(preprocessing, "masks", str(experiment), "--output", str(run))
        settings, output = root / "settings.toml", root / "features"
        command("fiberfeatures", "settings", "-o", str(settings), "--run-folder", str(run))
        settings.write_text(filled(settings.read_text(encoding="utf-8")), encoding="utf-8")
        # Exit status 3: the output is written and one image failed.
        command(
            "fiberfeatures", "run", str(run), "--settings", str(settings),
            "--output", str(output), expected=3,
        )  # fmt: skip

        target = args.out / "cells"
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for name in TABLES:
            shutil.copyfile(output / name, target / name)
        record = (output / RECORD).read_text(encoding="utf-8").replace(str(root), "<run>")
        (target / RECORD).write_text(record, encoding="utf-8", newline="\n")
    provenance = {
        "fiberfeatures_commit": commit,
        "fiberfeatures_version": version,
        "script": "make_exports.py",
        "command": "fiberfeatures run (cellular mode, device cpu, CSV)",
        "images": "drawn by the script; none from a microscope",
        "installed": {
            package: importlib.metadata.version(package)
            for package in (
                "morphobricks-preprocessing",
                "cellpatcher",
                "morphobricks-normalization",
                "numpy",
                "pandas",
                "torch",
            )
        },
        "python": sys.version.split()[0],
    }
    (target / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for path in sorted(target.iterdir()):
        text = path.read_text(encoding="utf-8")
        if re.search(r"/home/|/Users/|/tmp/|\\Users\\", text) or str(Path.home().name) in text:
            raise SystemExit(f"{path.name} holds a path or user name of this computer")
        print(path.name, len(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
