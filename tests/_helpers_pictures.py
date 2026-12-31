"""A small experiment of drawn images for the tests of the page's pictures.

Two conditions, three repeats, two images each (48 by 60 pixels, 0.5 µm), two channels. Every image
holds six rectangles, numbered from 11, two of them side by side. ``DNA`` is bright inside the
rectangles, ``Act`` is the same everywhere. ``drug`` rectangles are longer and brighter. The run is
made by preprocessing itself; the table is read from the drawn outlines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from morphobricks_preprocessing import MANIFEST_FILENAME, AxisMapping
from morphobricks_preprocessing.description import (
    Channel,
    Condition,
    Description,
    Mask,
    Member,
    Repeat,
    Unit,
)
from morphobricks_preprocessing.testing_described import publish_and_run

from morphocoverage.workflows._cell_images import CellImages

CHANNELS, REPEATS, CONDITIONS = ("DNA", "Act"), ("r1", "r2", "r3"), ("ctrl", "drug")
SHAPE, PIXEL, FIRST = (48, 60), 0.5, 11
# The first row and column of each rectangle: the first touches the edge, two touch each other.
CORNERS = ((0, 0), (4, 20), (4, 40), (26, 4), (26, 24), (26, 42))


def outlines(condition: str, repeat: str, image: int) -> np.ndarray:
    """The drawn outlines of one image: rectangles of 8 rows and 7 to 13 columns."""
    labels = np.zeros(SHAPE, np.uint16)
    for i, (y, x) in enumerate(CORNERS):
        width = 6 + (i + image + REPEATS.index(repeat)) % 5 + 3 * (condition == "drug")
        labels[y : y + 8, x : x + width] = FIRST + i
    return labels


def _description() -> Description:
    unit = {"single": Unit("single", CHANNELS)}
    return Description(
        conditions={"ctrl": Condition("ctrl"), "drug": Condition("drug", reference="ctrl")},
        channels={name: Channel() for name in CHANNELS},
        repeats={
            r: Repeat(True, "2026-01-01", {c: Member(r, 2, unit) for c in CONDITIONS})
            for r in REPEATS
        },
        used_ids={
            "conditions": CONDITIONS,
            "channels": CHANNELS,
            "repeats": REPEATS,
            "technical_repeats": ("single",),
        },
        masks={"nuclei": Mask("nuclei", "instances")},
    )


def drawn_run(root: Path) -> tuple[CellImages, pd.DataFrame, pd.DataFrame]:
    """The images, and the tables of the observations and the fields measured in them."""
    rows, axes = [], {"axes": "CYX", "PhysicalSizeX": PIXEL, "PhysicalSizeY": PIXEL}
    axes |= {"PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"}
    for condition in CONDITIONS:
        for repeat in REPEATS:
            for image in range(2):
                labels = outlines(condition, repeat, image)
                noise = np.random.default_rng(image).integers(0, 20, (2, *SHAPE))
                pixels = (100 + noise).astype(np.uint16)
                for label in np.unique(labels[labels > 0]):
                    bright = 500 + 7 * (label - FIRST) + 5 * image + 200 * (condition == "drug")
                    pixels[0][labels == label] += np.uint16(bright)
                name = Path(condition, repeat, f"img{image}")
                path = root / "experiment" / f"{name}.ome.tif"
                path.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(path, pixels, photometric="minisblack", metadata=axes, ome=True)
                path = root / "masks" / f"{name}_nuclei.tif"
                path.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(path, labels, metadata={"axes": "YX"})
                for label in np.unique(labels[labels > 0]):
                    area = (labels == label).sum() * PIXEL**2
                    bright = pixels[0][labels == label].mean()
                    rows.append((condition, repeat, f"img{image}", label, area, bright))
    columns = ["condition", "biological_repeat", "position_id", "label_id", "area", "DNA__mean"]
    objects = pd.DataFrame(rows, columns=columns).assign(technical_repeat="single")
    objects["image_file"] = objects["position_id"] + ".ome.tif"
    objects["repeat_group"] = objects["biological_repeat"]
    fields = ["condition", "biological_repeat", "repeat_group", "technical_repeat", "position_id"]
    fovs = objects[[*fields, "image_file"]].drop_duplicates().reset_index(drop=True)
    run = publish_and_run(
        root,
        root / "experiment",
        root / "masks",
        AxisMapping("CYX", ("C", "Y", "X")),
        _description(),
    )
    assert (run.output / MANIFEST_FILENAME).is_file()
    return CellImages(run.output, "nuclei"), objects, fovs
