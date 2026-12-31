"""The HTML report's interactive feature figures (private; ``html_report``), drawn by
plotly.js in the page from the numbers of the static figures.

- ``plotly_js``: the plotly.js bundle the page embeds once (``assets/``, MIT licence), so the
  figures work offline.
- ``feature_specs``: per static figure of ``workflows.plots`` (one feature, one part of its
  conditions), the data the page's script draws: every observation as a point at its
  cluster (a condition and biological repeat, side by side as in the static figure), in
  its condition's colour (``_palette.COLOURS``, as the PCA and UMAP), with its repeat,
  technical repeat and field on hover; each cluster's median and quartiles, the very
  numbers of the static figure (``Figure.cluster_summaries``); and every pair of conditions
  (``Figure.pairwise``) for the matrix under it. Beyond ``MAX_POINTS`` observations a
  figure shows a seeded sample of each cluster in proportion (the summaries and tests keep
  every observation), and says so.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._palette import COLOURS
from .._repeat_groups import repeat_level
from .._style import condition_name
from ..data_check import validate_input_tables
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN
from ..plots_pairwise import (
    ALPHA,
    CELL_PANEL,
    D_CAP,
    PAIRED_PANEL,
    SIZE_PANEL,
    UNRESOLVED_MARK,
    format_p,
    p_shade,
    paired_square,
)
from ..sampling_unit._null_counts import UNRESOLVED
from ..sampling_unit._text_bank import section
from ..schema import fov_positions
from ._rare_share import plotted_values

HOVER = section("conditions").hover

ASSET = Path(__file__).with_name("assets") / "plotly-cartesian.min.js"
MAX_POINTS = 4000
JITTER = 0.36
# With this many values or fewer in a typical repeat, a condition's repeats share one column.
FEW_VALUES = 3


@cache
def plotly_js() -> str:
    """The plotly.js bundle, as text for a ``<script>`` element."""
    return ASSET.read_text(encoding="utf-8").replace("</script", "<\\/script")


def _number(value: Any, digits: int = 4) -> float | None:
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def _observations(
    prepared: pd.DataFrame, fovs: pd.DataFrame, feature: str, setup: Any
) -> pd.DataFrame:
    """Every observation's value and labels, on the values the static figures plot (the
    labelled share per field, ``_rare_share.plotted_values``)."""
    prepared = plotted_values(prepared, fovs, setup, feature)
    data = validate_input_tables(prepared, fovs=fovs, feature_cols=[feature], **setup.common)
    meta = data.fovs.iloc[fov_positions(data, data.fovs)].reset_index(drop=True)
    frame = pd.DataFrame({"value": data.feature_values(feature)})
    for name, column in (
        ("condition", CONDITION_COLUMN),
        # The static figure's biological-repeat level, under the clusters' key (#642).
        (REPEAT_COLUMN, repeat_level(data.group_cols)),
        ("technical", TECHNICAL_REPEAT_COLUMN),
        ("field", data.fov_col),
    ):
        frame[name] = meta[column].to_numpy() if column in meta else None
    return frame[np.isfinite(frame["value"])]


def _pairwise(table: pd.DataFrame, names: list[Any]) -> dict[str, Any] | None:
    """The three heatmaps of every pair, each pair once, its row's condition against its
    column's: Cohen's d, the randomization test's p and the paired t-test's (owner, 28 December
    2026)."""
    n = len(names)
    if n < 2 or table is None or table.empty:
        return None
    lookup = {(r.first, r.second): r for r in table.itertuples()}
    cells = {SIZE_PANEL: _d_cell, CELL_PANEL: _p_cell, PAIRED_PANEL: _paired_cell}
    panels = {
        panel: {
            "z": [[None] * n for _ in range(n)],
            "text": [[""] * n for _ in range(n)],
            "hover": [[""] * n for _ in range(n)],
            "scale": "d" if panel == SIZE_PANEL else "p",
        }
        for panel in cells
    }
    for i, row in enumerate(names):
        for j, column in enumerate(names[:i]):
            pair = lookup.get((row, column)) or lookup.get((column, row))
            if pair is None:
                continue
            for panel, cell in cells.items():
                drawn = panels[panel]
                drawn["z"][i][j], drawn["text"][i][j], drawn["hover"][i][j] = cell(
                    pair, row, column
                )
    return {"names": [str(c) for c in names], **panels, "alpha": ALPHA, "cap": D_CAP}


# A square: its shade (0: drawn at the pale end, to show its mark), its text and its hover.
_Cell = tuple[float, str, str]


def _d_cell(pair: Any, row: Any, column: Any) -> _Cell:
    """Cohen's d of ``row`` minus ``column``."""
    value = pair.d if pair.first == row else -pair.d
    d = _number(value, 3)
    batch = pair.shared_repeats == 0
    text = "–" if d is None else f"{value:+z.2f}" + ("†" if batch else "")
    mine, theirs = (pair.observations, pair.second_observations)
    if pair.first != row:
        mine, theirs = theirs, mine
    hover = f"{row} minus {column}: Cohen's d {text} ({mine} vs {theirs} observations)"
    hover += HOVER["batch"] if batch else ""
    return 0.0 if d is None else d, text, hover


def _p_cell(pair: Any, row: Any, column: Any) -> _Cell:
    """The randomization test's p."""
    p = float(pair.p)
    if pair.status == UNRESOLVED:
        # Tested, without a p: "unresolved", as its "?" says (review of #681).
        reason = UNRESOLVED.removeprefix("numerically unresolved: ")
        return 0.0, UNRESOLVED_MARK, f"{row} and {column}: unresolved ({reason})"
    if not np.isfinite(p):
        return 0.0, "–", f"{row} and {column}: not tested ({pair.status})"
    text = format_p(p)
    return round(p_shade(p), 3), text, f"{row} and {column}: randomization test on d, p {text}"


def _paired_cell(pair: Any, row: Any, column: Any) -> _Cell:
    """The paired t-test's p, or why there is none, never "not significant" (#90)."""
    value, text, words = paired_square(pair)
    if not np.isfinite(value):
        return 0.0, text, f"{row} and {column}: {words}"
    held = {"n": pair.shared_repeats, "values": pair.paired_values, "p": text}
    return round(p_shade(value), 3), text, HOVER["paired"].format(row=row, column=column, **held)


def _points(frame: pd.DataFrame, summaries: pd.DataFrame, seed: int) -> dict[str, Any]:
    """The observations of the figure's clusters, jittered within each, at most
    ``MAX_POINTS`` (a seeded sample of each cluster in proportion)."""
    pooled = summaries[REPEAT_COLUMN].isna().all()
    rng = np.random.default_rng(seed)
    total = 0
    chunks = []
    for row in summaries.itertuples():
        mine = frame["condition"] == row.condition
        if not pooled:
            mine &= frame[REPEAT_COLUMN] == getattr(row, REPEAT_COLUMN)
        block = frame[mine]
        total += len(block)
        chunks.append((row, block))
    share = min(1.0, MAX_POINTS / total) if total else 1.0
    out: dict[str, Any] = {"x": [], "y": [], "cluster": [], "label": [], "shape": []}
    for index, (row, block) in enumerate(chunks):
        if share < 1.0 and len(block):
            keep = max(1, round(len(block) * share))
            block = block.iloc[np.sort(rng.choice(len(block), keep, replace=False))]
        jitter = rng.uniform(-JITTER, JITTER, size=len(block)) * row.width
        out["x"] += [round(float(row.x + j), 3) for j in jitter]
        out["y"] += [_number(v) for v in block["value"]]
        out["cluster"] += [index] * len(block)
        # Each technical repeat's shape, by its rank within the biological repeat, as in the
        # static figure.
        ranks = {t: i for i, t in enumerate(dict.fromkeys(block["technical"]))}
        out["shape"] += [ranks[t] for t in block["technical"]]
        out["label"] += [
            " · ".join(
                str(v) for v in values if v is not None and pd.notna(v) and str(v) != "single"
            )
            for values in block[[REPEAT_COLUMN, "technical", "field"]].itertuples(index=False)
        ]
    out["alone"] = [int(block["value"].notna().sum()) == 1 for _, block in chunks]
    out["shown"], out["total"] = len(out["x"]), total
    return out


def one_column(figure: Any) -> bool:
    """Whether the page draws every condition's repeats in one column: several repeats, with
    ``FEW_VALUES`` or fewer in a typical one (a blot, one value for each repeat)."""
    summaries = getattr(figure, "cluster_summaries", None)
    if summaries is None or summaries.empty or summaries[REPEAT_COLUMN].isna().any():
        return False
    held = summaries.loc[summaries["n"] > 0, "n"]
    several = summaries[REPEAT_COLUMN].nunique() > 1
    return several and len(held) > 0 and float(held.median()) <= FEW_VALUES


def one_value(figure: Any) -> bool:
    """Whether each repeat of the ``figure`` holds one value at most (a blot)."""
    return bool(figure.cluster_summaries["n"].max() <= 1)


def _one_column(spec: dict[str, Any], repeats: list[str], named: bool) -> dict[str, Any]:
    """``spec`` with one column for each condition: its repeats from left to right, always in the
    same order (``repeats``), with the median and quartiles of all its values; ``named``:
    with the repeat of each point, to write above it."""
    points, clusters = spec["points"], spec["clusters"]
    owner = np.array([clusters[k]["condition"] for k in points["cluster"]])
    place = {r: (i - (len(repeats) - 1) / 2) / len(repeats) for i, r in enumerate(repeats)}
    values = np.array(points["y"], dtype=float)
    points["x"] = [
        round(int(c) + 0.6 * place[clusters[k][REPEAT_COLUMN]], 3)
        for c, k in zip(owner, points["cluster"], strict=True)
    ]
    merged, alone = [], []
    for index, condition in enumerate(spec["conditions"]):
        mine = values[owner == index]
        low, middle, high = np.quantile(mine, [0.25, 0.5, 0.75]) if len(mine) else [np.nan] * 3
        condition["centre"] = index
        merged.append(
            {
                "condition": index,
                REPEAT_COLUMN: None,
                "x": index,
                "width": 1.0,
                "median": _number(middle),
                "low": _number(low),
                "high": _number(high),
            }
        )
        alone.append(len(mine) == 1)
    above = [
        {REPEAT_COLUMN: clusters[k][REPEAT_COLUMN], "x": x}
        for k, x in zip(points["cluster"], points["x"], strict=True)
    ]
    points["cluster"], points["alone"] = [int(c) for c in owner], alone
    return {**spec, "clusters": merged, "one_column": True, "named": above if named else []}


def caption_lines(figure: Any) -> list[str]:
    """The clauses of the static figure's title, with what hovering a point gives."""
    lines = [line.strip() for line in getattr(figure, "caption", "").split("\n") if line.strip()]
    if len(lines) > 1:
        lines[1] += HOVER["dot"]
    return lines


def feature_specs(
    drawn: dict[str, list[Any]],
    prepared: pd.DataFrame,
    fovs: pd.DataFrame,
    setup: Any,
    colours: dict[Any, str],
    names: dict[str, str],
) -> list[dict[str, Any]]:
    """One spec per static figure (see the module); ``names`` are the figures' file names,
    ``colours`` each condition's colour."""
    specs = []
    for feature, parts in drawn.items():
        frame = _observations(prepared, fovs, feature, setup)
        for index, figure in enumerate(parts, start=1):
            summaries = getattr(figure, "cluster_summaries", None)
            if summaries is None or summaries.empty:
                continue
            conditions = list(dict.fromkeys(summaries["condition"]))
            centres = summaries.groupby("condition", sort=False)["x"].agg(["min", "max"])
            name = names[f"{feature}#{index}"]
            own = getattr(figure, "colours", {})
            spec = {
                "id": name,
                "feature": str(feature),
                "ylabel": figure.axes[0].get_ylabel(),
                "from_zero": figure.from_zero,
                "conditions": [
                    {
                        "name": condition_name(c),
                        "centre": round(float(centres.loc[c].mean()), 3),
                        # The static figure's own colours: each part colours its own.
                        "colour": own.get(c, colours.get(c, COLOURS[0])),
                    }
                    for c in conditions
                ],
                "clusters": [
                    {
                        "condition": conditions.index(row.condition),
                        REPEAT_COLUMN: None
                        if getattr(row, REPEAT_COLUMN) is None
                        or pd.isna(getattr(row, REPEAT_COLUMN))
                        else str(getattr(row, REPEAT_COLUMN)),
                        "x": round(float(row.x), 3),
                        "width": float(row.width),
                        "median": _number(row.median),
                        "low": _number(row.quartile_low),
                        "high": _number(row.quartile_high),
                    }
                    for row in summaries.itertuples()
                ],
                "points": _points(frame, summaries, setup.random_state + index),
                "pairwise": _pairwise(getattr(figure, "pairwise", None), conditions),
            }
            if one_column(figure):
                repeats = sorted({str(r) for r in summaries[REPEAT_COLUMN]})
                spec = _one_column(spec, repeats, one_value(figure))
            specs.append(spec)
    return specs
