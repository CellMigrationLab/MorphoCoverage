"""Make the README "What can you use it for?" figure.

Output: docs/images/morphocoverage_report_cells_area.png.

Input -> what the REPORT asks -> what you get, from one real run; nothing is invented. The run:
the JUMP Target2 subset (cpg0016-jump, source_4), DMSO (well E08, the control) and BI-2536 (well
D07), fields f01 and f02 of plates BR00121438, BR00121430 and BR00121427 (biological repeats
2021_04_26, 2021_06_07 and 2021_07_26), 12 fields and 916 cells, measured by MorphoFeature and
reported by MorphoCoverage's run_folder on MorphoFeature's output (the end-to-end check of
8-9 Dec 2026, MorphoCoverage 0.3.0 candidate d9e596c, aim population, readout Cells__area).

- Input: rows of the output's coverage tables (coverage/Cells/fovs.parquet and
  tables/morphoobjects.parquet), as the report read them.
- What it asks: the questions and the markers of the report's "At a glance", parsed from its
  report.html.
- What you get: a screenshot of report.html (headless Google Chrome), panel A of the report's
  figures/Cells__area.png at its own pixels, and the "Did I image enough?" answer as written.

The figure shows no channel name (the run's description declared its channels in the wrong
order; Cells__area needs none).

Not part of the package and not run by the tests. Needs pandas, matplotlib, Pillow and
google-chrome. Run from the repository root:

    python tools/figures/readme_figure.py MORPHOFEATURE_OUTPUT REPORT_FOLDER
"""

from __future__ import annotations

import argparse
import html
import re
import subprocess
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PANEL_A = (0, 0, 975, 700)  # panel A of the report's 975 x 2244 figures/Cells__area.png
CHIP_COLOURS = {"ok": "#2e7d32", "caution": "#b26a00", "na": "#6b6b6b", "bad": "#c62828"}
STAGE = ("#1b6ca8", "#3a9d5d", "#b5520b")
OUT = Path("docs/images/morphocoverage_report_cells_area.png")


def glance(report: str) -> list[tuple[str, str, str, str]]:
    """Return the report's At a glance rows: question, chip kind, chip word, answer."""
    rows = re.findall(
        r'<span class="q">(.*?)<br><span class="chip (\w+)"><span aria-hidden="true">.*?</span> '
        r'(.*?)</span></span><span class="a">(.*?)</span></a>',
        report,
    )
    return [tuple(html.unescape(re.sub("<[^>]+>", "", part)) for part in row) for row in rows]


def screenshot(report: Path, chrome: str) -> Image.Image:
    """Render the top of report.html with headless Chrome and return it."""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "report.png"
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--window-size=900,1300",
                f"--screenshot={target}",
                report.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
        )
        return Image.open(target).convert("RGB")


def stage_title(fig: plt.Figure, x: float, number: int, text: str) -> None:
    """Write a numbered stage title in the stage colour."""
    fig.text(
        x,
        0.955,
        f"{number}  {text}",
        fontsize=15,
        fontweight="bold",
        color=STAGE[number - 1],
        va="center",
    )


def arrow(fig: plt.Figure, x0: float, x1: float, y: float = 0.55) -> None:
    """Draw a grey arrow between two stages."""
    fig.add_artist(
        matplotlib.patches.FancyArrowPatch(
            (x0, y),
            (x1, y),
            transform=fig.transFigure,
            color="#9a9a9a",
            mutation_scale=1.5,
            arrowstyle="simple,head_width=12,head_length=12",
        )
    )


def draw_input(fig: plt.Figure, output: Path) -> None:
    """Draw stage 1, rows of the feature table with their FOV and biological repeat."""
    coverage = output / "coverage" / "Cells"
    fovs = pd.read_parquet(coverage / "fovs.parquet")
    table = pd.read_parquet(coverage / "tables" / "morphoobjects.parquet")
    table = table.merge(fovs[["position_id", "repeat_group"]], on="position_id")
    excerpt = table.groupby(["condition", "repeat_group"]).head(1).iloc[[0, 2, 3, 5]]
    rows = [
        [r.position_id, r.condition, r.repeat_group, f"{r.Cells__area:,.0f}"]
        for _, r in excerpt.iterrows()
    ]
    fig.text(
        0.012, 0.89, "a feature table, one row per cell", fontsize=10.5, fontweight="bold", va="top"
    )
    axis = fig.add_axes((0.012, 0.6, 0.215, 0.24))
    axis.set_axis_off()
    shown = axis.table(
        cellText=rows + [["...", "", "", ""]],
        colLabels=["FOV", "condition", "repeat_group", "Cells__area"],
        loc="upper center",
        cellLoc="center",
        colWidths=[0.38, 0.18, 0.23, 0.21],
    )
    shown.auto_set_font_size(False)
    shown.set_fontsize(7.5)
    shown.scale(1, 1.6)
    fig.text(0.012, 0.47, "the design it reads", fontsize=10.5, fontweight="bold", va="top")
    counts = (fovs.position_id.nunique(), fovs.condition.nunique(), fovs.repeat_group.nunique())
    fig.text(
        0.012,
        0.43,
        f"{counts[0]} FOVs, the sampling unit\n{counts[1]} conditions "
        f"(control DMSO)\n{counts[2]} biological repeats\n{len(table)} cells, each its own "
        "individual",
        fontsize=9.5,
        va="top",
        linespacing=1.4,
    )
    fig.text(0.012, 0.22, "your declaration", fontsize=10.5, fontweight="bold", va="top")
    fig.text(
        0.012,
        0.18,
        'aim = "population"\nreadout = "Cells__area"\nfeatures = 6 columns',
        fontsize=9,
        family="monospace",
        va="top",
    )


def draw_questions(fig: plt.Figure, rows: list[tuple[str, str, str, str]]) -> None:
    """Draw stage 2, the report's questions, each with the marker this run got."""
    fig.text(
        0.25,
        0.89,
        "REPORT, after imaging: the questions\nand this run's answers",
        fontsize=10.5,
        fontweight="bold",
        va="top",
    )
    for index, (question, kind, word, _) in enumerate(rows):
        y = 0.79 - index * 0.075
        fig.text(0.25, y, question, fontsize=9.5, va="top", wrap=True)
        fig.text(
            0.25,
            y - 0.032,
            f" {word} ",
            fontsize=8.5,
            va="top",
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "lw": 0, "fc": CHIP_COLOURS.get(kind, "#6b6b6b")},
        )
    fig.text(
        0.25,
        0.155,
        "also: what these data cannot tell, and\n"
        "OPTIMISE (how many fields, wells and\nrepeats to plan) and LIVE (continue or\n"
        "stop on the microscope)",
        fontsize=9,
        va="top",
        color="#333333",
    )


def draw_output(fig: plt.Figure, page: Image.Image, figure: Image.Image, answer: str) -> None:
    """Draw stage 3, the report page, its readout figure and one answer."""
    axis = fig.add_axes((0.49, 0.05, 0.27, 0.83))
    axis.imshow(np.asarray(page))
    axis.set_xticks([]), axis.set_yticks([])
    axis.set_title("report.html (also as text)", fontsize=10)
    axis = fig.add_axes((0.775, 0.45, 0.22, 0.42))
    axis.imshow(np.asarray(figure.crop(PANEL_A)))
    axis.set_axis_off()
    axis.set_title("its readout figure, by biological repeat", fontsize=10)
    fig.text(
        0.775,
        0.44,
        "each point a cell; median and 95% interval\nfrom resampling fields",
        fontsize=8.5,
        va="top",
        color="#333333",
    )
    fig.text(0.775, 0.34, "Did I image enough?", fontsize=10, fontweight="bold", va="top")
    fig.text(0.775, 0.305, textwrap.fill(answer, 46), fontsize=8.5, va="top")


def main() -> None:
    """Draw the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="MorphoFeature's output folder")
    parser.add_argument("report", type=Path, help="MorphoCoverage's output folder")
    parser.add_argument("--chrome", default="google-chrome")
    args = parser.parse_args()

    rows = glance((args.report / "report.html").read_text(encoding="utf-8"))
    answer = next(a for q, _, _, a in rows if q == "Did I image enough?")
    fig = plt.figure(figsize=(15, 7), dpi=90)
    stage_title(fig, 0.012, 1, "Input")
    stage_title(fig, 0.25, 2, "What it asks")
    stage_title(fig, 0.49, 3, "What you get")
    draw_input(fig, args.output)
    arrow(fig, 0.215, 0.245)
    draw_questions(fig, rows)
    arrow(fig, 0.455, 0.485)
    figure = Image.open(args.report / "figures" / "Cells__area.png").convert("RGB")
    if figure.size != (975, 2244):
        raise SystemExit(f"unexpected figure size {figure.size}: check PANEL_A")
    draw_output(fig, screenshot(args.report / "report.html", args.chrome), figure, answer)
    fig.savefig(OUT, dpi=90)
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
