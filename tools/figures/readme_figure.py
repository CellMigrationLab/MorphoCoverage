"""Make the README "What can you use it for?" figure, a crop of a real REPORT figure.

Output: docs/images/morphocoverage_report_cells_area.png, a crop of a figure MorphoCoverage's
REPORT wrote on a real run; nothing is redrawn. The run: the JUMP Target2 subset (cpg0016-jump,
source_4), DMSO (well E08) and BI-2536 (well D07), fields f01 and f02 of plates BR00121438,
BR00121430 and BR00121427 (biological repeats 2021_04_26, 2021_06_07 and 2021_07_26), 12 fields
and 916 cells, measured by MorphoFeature and reported by MorphoCoverage's run_folder on
MorphoFeature's output (the end-to-end check of 8-9 Dec 2026, MorphoCoverage 0.3.0 candidate
d9e596c, control DMSO, readout Cells__area). The report's file is figures/Cells__area.png.

Kept: panel A (each biological repeat side by side) and its legend paragraph, at the report's
own pixels. Left out: panels B and C, the pairwise test tables, which the report explains
beside them.

Not part of the package and not run by the tests. Needs Pillow. Run from the repository root:

    python tools/figures/readme_figure.py REPORT_FIGURES/Cells__area.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

PANEL_A = (0, 700)  # rows of panel A in the report's 975 x 2244 figure
LEGEND_A = (1420, 1582)  # rows of "Legend:" and the (A) paragraph
OUT = Path("docs/images/morphocoverage_report_cells_area.png")


def main() -> None:
    """Crop panel A and its legend from the report's figure and stack them."""
    parser = argparse.ArgumentParser()
    parser.add_argument("figure", type=Path, help="the report's figures/Cells__area.png")
    args = parser.parse_args()

    source = Image.open(args.figure).convert("RGB")
    if source.size != (975, 2244):
        raise SystemExit(f"unexpected figure size {source.size}: check the crop rows")
    width = source.width
    parts = [source.crop((0, top, width, bottom)) for top, bottom in (PANEL_A, LEGEND_A)]
    stacked = Image.new("RGB", (width, sum(p.height for p in parts)), "white")
    offset = 0
    for part in parts:
        stacked.paste(part, (0, offset))
        offset += part.height
    stacked.save(OUT, optimize=True)
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
