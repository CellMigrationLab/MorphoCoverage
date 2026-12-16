"""A feature table in fiberfeatures' column layout, for the entry on a feature table (Spec ADR 0007
T13), built without fiberfeatures.

``fiber_table(root)`` writes ``features.csv`` as ``fiberfeatures run`` writes it in its cell mode
(one row per cell and channel; the identity, channel and request columns of its
``features.py``, ``position_id`` empty since one file is one field) and ``fovs.csv`` as it writes
it (owner answer Q-T3: one row per processed field, a field without observations included). Two
channels, ``collagen`` and ``nuclei``; two conditions, the folder ``control`` (ID ``ctrl``) and
``drugA`` (ID ``drug_a``), in three biological repeats paired by ``repeat_group``; four fields
each, the last field of ``drugA`` in the first repeat empty. ``coherency_mean`` holds no value in
any row (a feature fiberfeatures could not measure), ``entropy_mean`` a few missing values.

``other_tool_table(root)`` writes the same collagen rows as another tool would name them
(``Treatment``, ``Biological Replicate``, ``Pair``, ``ImageNumber``, ``Well``), without a FOV table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ("collagen", "nuclei")
CONDITIONS = {"control": "ctrl", "drugA": "drug_a"}
REPEATS = ("2026_01_10", "2026_01_17", "2026_01_24")
FEATURES = ["nematic_order", "linearity_mean", "entropy_mean"]
EMPTY_FEATURE = "coherency_mean"
FIELDS = 4
CELLS = 6
# The run's keys and the keys that say how to read the table, all in [entry] (Spec ADR 0013).
TABLE_RUN = {
    "aim": "population",
    "features": [*FEATURES, EMPTY_FEATURE],
    "readout": "nematic_order",
    "observation_unit": "cell",
    "control": {"condition": "ctrl"},
}
TABLE_READ = {"fovs": "fovs.csv", "select": {"channel": "collagen"}}
TABLE_SETTINGS = {"entry": {**TABLE_RUN, **TABLE_READ}}
OTHER_COLUMNS = {
    "condition": "Treatment",
    "biological_repeat": "Biological Replicate",
    "repeat_group": "Pair",
    "image_file": "ImageNumber",
    "technical_repeat": "Well",
}


def _field_rows() -> tuple[list[dict], list[dict]]:
    """The cell rows and the FOV rows of every field."""
    cells, fields = [], []
    for r, repeat in enumerate(REPEATS):
        for condition, condition_id in CONDITIONS.items():
            for f in range(FIELDS):
                image = f"{condition}_{repeat}_img{f:02d}.tif"
                field = {
                    "condition": condition,
                    "biological_repeat": repeat,
                    "technical_repeat": "single",
                    "image_file": image,
                    "condition_id": condition_id,
                    "repeat_group": f"rep{r + 1}",
                }
                fields.append(field)
                empty = condition == "drugA" and r == 0 and f == FIELDS - 1
                for label in range(1, 0 if empty else CELLS + 1):
                    shift = 0.08 * (condition == "drugA") + 0.02 * r
                    cells.append({**field, "label_id": label, "shift": shift})
    return cells, fields


def fiber_tables(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``features.csv`` and ``fovs.csv`` as DataFrames (see the module)."""
    rng = np.random.default_rng(seed)
    cells, fields = _field_rows()
    rows = []
    for cell in cells:
        for c, channel in enumerate(CHANNELS):
            shift = cell["shift"]
            rows.append(
                {
                    "sample_id": Path(cell["image_file"]).stem,
                    "condition": cell["condition"],
                    "biological_repeat": cell["biological_repeat"],
                    "technical_repeat": cell["technical_repeat"],
                    "image_id": Path(cell["image_file"]).stem,
                    "position_id": None,
                    "image_file": cell["image_file"],
                    "c": c,
                    "channel": channel,
                    "channel_id": f"ch_{channel}",
                    "condition_id": cell["condition_id"],
                    "repeat_group": cell["repeat_group"],
                    "label_id": cell["label_id"],
                    "nematic_order": 0.5 + shift + rng.normal(0, 0.05),
                    "linearity_mean": 0.3 + rng.normal(0, 0.04),
                    "entropy_mean": 0.8 + rng.normal(0, 0.03),
                    EMPTY_FEATURE: np.nan,
                    "labels_file": f"labels/{Path(cell['image_file']).stem}.tif",
                }
            )
    features = pd.DataFrame(rows)
    features.loc[features.index[[3, 40]], "entropy_mean"] = np.nan
    return features, pd.DataFrame(fields)


def fiber_table(root: Path) -> Path:
    """``root/features.csv`` and ``root/fovs.csv`` (see the module); the table's path."""
    root.mkdir(parents=True, exist_ok=True)
    features, fovs = fiber_tables()
    features.to_csv(root / "features.csv", index=False)
    fovs.to_csv(root / "fovs.csv", index=False)
    return root / "features.csv"


def other_tool_table(root: Path) -> Path:
    """``root/measurements.tsv``: the collagen rows under another tool's names (see the
    module), tab-separated, without a FOV table."""
    root.mkdir(parents=True, exist_ok=True)
    features = fiber_tables()[0]
    collagen = features.loc[features["channel"] == "collagen", ["label_id", *FEATURES]]
    named = features.loc[collagen.index, list(OTHER_COLUMNS)].rename(columns=OTHER_COLUMNS)
    table = pd.concat([named, collagen], axis=1)
    table.to_csv(root / "measurements.tsv", sep="\t", index=False)
    return root / "measurements.tsv"
