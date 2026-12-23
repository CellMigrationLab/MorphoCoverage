"""Write the made-up patch table and its FOV table (README.md): no real image or value.

Usage::

    python data/morphobricks/make_made_up.py

Three biological repeats of two conditions, named made up so that a report on them says so,
4 images each, 4 patches an image, with every column of ``fiberfeatures_patches.csv`` in its
order. Known by construction: ``made_up_treated`` has a higher ``nematic_order``, no other
feature differs, and the last image of the control in ``rep2`` holds no patch, so only the FOV
table lists it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONDITIONS = ("made_up_control", "made_up_treated")
EMPTY = "made_up_control_rep2_4.tif"
SIDE = 512
# Mean, SD between images and SD between the patches of an image.
FEATURES = {
    "linearity_mean": (0.55, 0.01, 0.02),
    "entropy_mean": (0.84, 0.005, 0.01),
    "bundle_evidence_mean": (0.012, 0.0005, 0.001),
    "nematic_order": (0.60, 0.01, 0.03),
    "pixel_category_network_fraction": (0.50, 0.01, 0.03),
}
SHIFT = {"nematic_order": 0.15}


def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The patches and the images, the same on every call."""
    rng = np.random.default_rng(0)
    columns = pd.read_csv(HERE / "fiberfeatures_patches.csv", nrows=0).columns
    patches, images = [], []
    for repeat in ("rep1", "rep2", "rep3"):
        for condition in CONDITIONS:
            for number in range(1, 5):
                image = {
                    "image_file": f"{condition}_{repeat}_{number}.tif",
                    "condition": condition,
                    "biological_repeat": repeat,
                    "technical_repeat": "single",
                    "repeat_group": repeat,
                }
                images.append(image)
                means = {
                    name: rng.normal(mean + (condition == CONDITIONS[1]) * SHIFT.get(name, 0), sd)
                    for name, (mean, sd, _) in FEATURES.items()
                }
                values = {
                    name: rng.normal(means[name], within, 4).round(6)
                    for name, (_, _, within) in FEATURES.items()
                }
                if image["image_file"] != EMPTY:
                    patches += [_patch(image, len(images) - 1, i, values) for i in range(4)]
    return pd.DataFrame(patches).reindex(columns=columns), pd.DataFrame(images)


def _patch(image: dict, index: int, number: int, values: dict) -> dict:
    """One patch of ``image``: its features and where it was cut (a grid of 2 by 2)."""
    row, column = divmod(number, 2)
    box = {
        "y0": row * SIDE,
        "y1": (row + 1) * SIDE,
        "x0": column * SIDE,
        "x1": (column + 1) * SIDE,
    }
    name = f"image_{index:04d}"
    pixels = SIDE * SIDE
    return {
        **{key: value for key, value in image.items() if key != "repeat_group"},
        **{feature: found[number] for feature, found in values.items()},
        **{f"patch_raw_{side}": at for side, at in box.items()},
        **{f"patch_{side}": at for side, at in box.items()},
        "sample_id": image["image_file"].removesuffix(".tif"),
        "roi_name": "patch",
        "roi_area_px": pixels,
        "patch_id": f"{name}_grid_{number:05d}",
        "patcher_image_id": name,
        "patcher_mode": "grid",
        "patch_height": SIDE,
        "patch_width": SIDE,
        "patch_coverage": 1.0,
        "patch_original_coverage": 1.0,
        "patch_touches_border": True,
        "patch_area_px": pixels,
        "patch_original_area_px": pixels,
        "patch_measured_area_px": pixels,
        "patch_clipped_fraction": 0.0,
        "patch_was_clipped": False,
        "patch_center_y": box["y0"] + SIDE / 2,
        "patch_center_x": box["x0"] + SIDE / 2,
        "image_path": f"made_up/{image['condition']}/{image['image_file']}",
    }


def main() -> None:
    """Write both tables beside this script."""
    patches, images = tables()
    patches.to_csv(HERE / "made_up_patches.csv", index=False, lineterminator="\n")
    images.to_csv(HERE / "made_up_fovs.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
