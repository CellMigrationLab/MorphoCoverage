"""Make the README "What can you use it for?" figure.

Output: docs/images/morphocoverage_report_cells_area.png.

Input (MorphoFeature's export, any feature table, or a LIVE folder; the design it reads: FOVs,
conditions, biological repeats) -> the modes (REPORT, OPTIMISE, LIVE) and the questions the
REPORT answers, with this run's markers -> output (report.html and its readout figure). Labels
only; the README caption carries the rest. Nothing is invented. The run: the JUMP Target2
subset (cpg0016-jump, source_4), DMSO (well E08, the control) and BI-2536 (well D07), fields
f01 and f02 of plates BR00121438, BR00121430 and BR00121427 (biological repeats 2021_04_26,
2021_06_07 and 2021_07_26), 12 fields and 916 cells, measured by MorphoFeature and reported by
MorphoCoverage's run_folder on MorphoFeature's output (the end-to-end check of 8-9 Dec 2026,
MorphoCoverage 0.3.0 candidate d9e596c, aim population, readout Cells__area).

- Input: the design drawn from the output's coverage/Cells/fovs.parquet and objects table (one
  square per FOV, one dot per cell, grouped by biological repeat).
- Questions: the report's "At a glance" rows and markers, parsed from its report.html, shown
  under short names (SHORT below).
- Output: a screenshot of report.html (headless Google Chrome) and panel A of the report's
  figures/Cells__area.png at its own pixels.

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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

PANEL_A = (0, 0, 975, 700)  # panel A of the report's 975 x 2244 figures/Cells__area.png
CHIP_COLOURS = {"ok": "#2e7d32", "caution": "#b26a00", "na": "#6b6b6b", "bad": "#c62828"}
SHORT = {  # the report's question -> the short name shown
    "The data": "Data clean?",
    "Fields to check (quality control)": "Fields to check?",
    "Are there populations or groups of cells?": "Groups of cells?",
    "Do the conditions differ?": "Conditions differ?",
    "Did I sample enough?": "Imaged enough?",
    "What limits the sampling?": "Sampling limit?",
    "Why count fields, and not only cells?": "Why count fields?",
    "Can these features detect what I care about?": "Features sensitive?",
}
WIDTH, HEIGHT = 16, 5.4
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


# --- shared look of the six MorphoBricks README figures (same block in each script) ---
INK, MUTED, RULE = "#191919", "#666666", "#d9d9d9"
STAGES = {"input": "#257de0", "does": "#6a4ce2", "output": "#f47230"}
OVERLAY = ("#f2a600", "#ee7fac", "#00b894", "#257de0")  # yellow, magenta, aqua, blue
CONDITION = {"DMSO": "#257de0", "BI-2536": "#f47230"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def stage(fig: plt.Figure, x: float, text: str, kind: str, y: float = 0.93) -> None:
    """Write a stage title (Input, what the brick does, Output) in its stage colour."""
    fig.text(x, y, text, fontsize=17, fontweight="bold", color=STAGES[kind])


def label(fig: plt.Figure, x: float, y: float, text: str, **style: object) -> None:
    """Write a short panel label."""
    fig.text(x, y, text, fontsize=style.pop("fontsize", 11), color=style.pop("color", INK), **style)


def arrow(fig: plt.Figure, x0: float, x1: float, y: float, colour: str = "#b5b5b5") -> None:
    """Draw the one arrow style of the set, in figure coordinates."""
    fig.add_artist(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            transform=fig.transFigure,
            color=colour,
            mutation_scale=1.4,
            arrowstyle="simple,head_width=11,head_length=11,tail_width=3.5",
        )
    )


def card(fig: plt.Figure, box: tuple, colour: str, fill: bool = True, width: float = 1.6) -> None:
    """Draw a rounded card (a box around a panel or a group), in figure coordinates."""
    x, y, w, h = box
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            transform=fig.transFigure,
            facecolor=colour + "14" if fill else "none",
            edgecolor=colour,
            linewidth=width,
            zorder=0,
        )
    )


def picture(
    fig: plt.Figure,
    box: tuple,
    pixels: np.ndarray,
    vmax: float | None = None,
    text: str = "",
    cmap: str = "gray",
) -> plt.Axes:
    """Draw one image without ticks or frame, with an optional short label underneath."""
    axis = fig.add_axes(box)
    axis.imshow(pixels, cmap=cmap, vmin=0 if vmax is not None else None, vmax=vmax)
    axis.set_axis_off()
    if text:
        axis.text(0.5, -0.04, text, transform=axis.transAxes, ha="center", va="top", fontsize=10)
    return axis


def outline(axis: plt.Axes, rectangles: list, colour: str, width: float = 0.9) -> None:
    """Outline rectangles given as (y0, y1, x0, x1) on an image axis."""
    for y0, y1, x0, x1 in rectangles:
        axis.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=colour, linewidth=width)
        )


# --- end of the shared look ---


def folder(fig: plt.Figure, x: float, y: float, w: float, h: float, colour: str) -> None:
    """Draw a folder icon (a tab and a body) in figure coordinates."""
    fig.add_artist(
        Polygon(
            [(x, y + h), (x, y + h + 0.03), (x + w * 0.35, y + h + 0.03), (x + w * 0.42, y + h)],
            transform=fig.transFigure,
            facecolor=colour + "55",
            edgecolor=colour,
            linewidth=1.4,
        )
    )
    card(fig, (x, y, w, h), colour)


def sheet(fig: plt.Figure, x: float, y: float, w: float, h: float) -> None:
    """Draw a table icon: a card with grid lines."""
    card(fig, (x, y, w, h), MUTED)
    for step in range(1, 4):
        fig.add_artist(
            Line2D(
                [x, x + w],
                [y + h * step / 4] * 2,
                transform=fig.transFigure,
                color=MUTED,
                linewidth=0.6,
            )
        )
        fig.add_artist(
            Line2D(
                [x + w * step / 4] * 2,
                [y, y + h],
                transform=fig.transFigure,
                color=MUTED,
                linewidth=0.6,
            )
        )


def draw_input(fig: plt.Figure, output: Path) -> None:
    """Draw the input: three kinds of source, and the design read from them (FOVs, cells)."""
    stage(fig, 0.015, "Input", "input")
    folder(fig, 0.015, 0.68, 0.05, 0.1, STAGES["input"])
    label(fig, 0.04, 0.63, "MorphoFeature", ha="center", fontsize=9.5)
    sheet(fig, 0.085, 0.68, 0.045, 0.12)
    label(fig, 0.1075, 0.63, "any table", ha="center", fontsize=9.5)
    folder(fig, 0.15, 0.68, 0.05, 0.1, OVERLAY[2])
    label(fig, 0.175, 0.63, "LIVE", ha="center", fontsize=9.5)
    coverage = output / "coverage" / "Cells"
    fovs = pd.read_parquet(coverage / "fovs.parquet")
    cells = pd.read_parquet(coverage / "objects.parquet").position_id.value_counts()
    rng = np.random.default_rng(0)
    for column, (repeat, group) in enumerate(fovs.groupby("repeat_group")):
        x0 = 0.015 + column * 0.064
        card(fig, (x0, 0.1, 0.058, 0.4), MUTED, fill=False, width=1)
        label(fig, x0 + 0.029, 0.04, f"repeat {column + 1}", ha="center", fontsize=9.5)
        for row, fov in enumerate(group.sort_values("condition").itertuples()):
            axis = fig.add_axes((x0 + 0.006, 0.405 - row * 0.095, 0.046, 0.085))
            axis.set_xticks([]), axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(True), spine.set_color(CONDITION[fov.condition])
                spine.set_linewidth(1.8)
            count = int(cells.get(fov.position_id, 0))
            axis.scatter(
                *rng.uniform(0.06, 0.94, (2, count)), s=1.2, color=CONDITION[fov.condition], lw=0
            )
            axis.set_xlim(0, 1), axis.set_ylim(0, 1)
    for index, (condition, colour) in enumerate(CONDITION.items()):
        label(fig, 0.015 + index * 0.075, 0.54, f"■ {condition}", color=colour, fontsize=9.5)


def draw_questions(fig: plt.Figure, rows: list[tuple[str, str, str, str]]) -> None:
    """Draw the modes, then the questions REPORT answers, each with this run's marker."""
    stage(fig, 0.255, "Modes", "does")
    for index, mode in enumerate(("REPORT", "OPTIMISE", "LIVE")):
        x = 0.26 + index * 0.082
        active = index == 0
        card(
            fig, (x, 0.74, 0.068, 0.08), STAGES["does"] if active else RULE, fill=active, width=1.6
        )
        label(
            fig,
            x + 0.034,
            0.78,
            mode,
            ha="center",
            va="center",
            fontsize=10,
            color=STAGES["does"] if active else MUTED,
            fontweight="bold",
        )
    for index, (question, kind, word, _) in enumerate(rows):
        y = 0.64 - index * 0.075
        label(fig, 0.262, y, SHORT.get(question, question), va="center", fontsize=10.5)
        fig.text(
            0.39,
            y,
            f" {word} ",
            fontsize=9,
            va="center",
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "lw": 0, "fc": CHIP_COLOURS.get(kind, MUTED)},
        )


def draw_output(fig: plt.Figure, page: Image.Image, figure: Image.Image) -> None:
    """Draw the output: the report page and its readout figure."""
    stage(fig, 0.56, "Output", "output")
    axis = fig.add_axes((0.56, 0.09, 0.2, 0.74))
    axis.imshow(np.asarray(page))
    axis.set_xticks([]), axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(True), spine.set_color(RULE)
    axis.set_xlabel("report.html", fontsize=10.5)
    axis = fig.add_axes((0.775, 0.18, 0.215, 0.62))
    axis.imshow(np.asarray(figure.crop(PANEL_A)))
    axis.set_axis_off()
    label(fig, 0.8825, 0.12, "readout by repeat", ha="center", fontsize=10.5)


def main() -> None:
    """Draw the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="MorphoFeature's output folder")
    parser.add_argument("report", type=Path, help="MorphoCoverage's output folder")
    parser.add_argument("--chrome", default="google-chrome")
    args = parser.parse_args()

    rows = glance((args.report / "report.html").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=90)
    draw_input(fig, args.output)
    arrow(fig, 0.21, 0.25, 0.45)
    draw_questions(fig, rows)
    arrow(fig, 0.51, 0.55, 0.45)
    figure = Image.open(args.report / "figures" / "Cells__area.png").convert("RGB")
    if figure.size != (975, 2244):
        raise SystemExit(f"unexpected figure size {figure.size}: check PANEL_A")
    draw_output(fig, screenshot(args.report / "report.html", args.chrome), figure)
    fig.savefig(OUT, dpi=90)
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
