"""Write the tiny tables the example notebook runs on in its tests and in CI (ADR 0014 G9, G10).

Four wells of the bundled idr0028 screen B (``data/crick_idr``): the negative control ``MOCK``
and the positive control ``YAP`` in biological repeats 1A and 2A, the first 12 fields of each
well in acquisition order with every nucleus of those fields, and every column. Run from the
repository root: ``PYTHONPATH=src python tests/notebook_tables/make_tables.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WELLS = {("MOCK", "1A", "B6"), ("MOCK", "2A", "K16"), ("YAP", "1A", "M23"), ("YAP", "2A", "N23")}
FIELDS_PER_WELL = 12
KEY = ["condition", "biological_repeat", "technical_repeat"]


def main() -> None:
    sys.path.insert(0, str(ROOT / "data" / "crick_idr"))
    from datasets import load

    objects, fovs = load("idr0028_screenB").tables
    wells = fovs[KEY].apply(tuple, axis=1).isin(WELLS)
    fovs = fovs[wells].sort_values([*KEY, "acquisition_order"]).groupby(KEY).head(FIELDS_PER_WELL)
    objects = objects.merge(fovs[[*KEY, "image_file"]], on=[*KEY, "image_file"])
    # mtime=0: the same tables give the same bytes.
    gzip = {"method": "gzip", "mtime": 0}
    fovs.to_csv(HERE / "fovs.csv.gz", index=False, compression=gzip)
    objects.to_csv(HERE / "objects.csv.gz", index=False, compression=gzip)
    print(f"{len(fovs)} fields, {len(objects)} objects")


if __name__ == "__main__":
    main()
