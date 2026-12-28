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
from ..data_check import validate_input_tables
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, TECHNICAL_REPEAT_COLUMN
from ..plots_pairwise import (
    ALPHA,
    APART,
    APART_MARK,
    CELL_PANEL,
    D_CAP,
    PAIRED_PANEL,
    UNRESOLVED_MARK,
    format_p,
    p_shade,
    paired_square,
)
from ..sampling_unit._null_counts import UNRESOLVED
from ..schema import fov_positions
from ._rare_share import plotted_values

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
    """The matrix of every pair: d in the lower-left triangle, the corrected p above."""
    n = len(names)
    if n < 2 or table is None or table.empty:
        return None
    lookup = {(r.first, r.second): r for r in table.itertuples()}
    d = [[None] * n for _ in range(n)]
    p = [[None] * n for _ in range(n)]
    text = [[""] * n for _ in range(n)]
    hover = [[""] * n for _ in range(n)]
    for i, row in enumerate(names):
        for j, column in enumerate(names):
            pair = lookup.get((row, column)) or lookup.get((column, row))
            if i == j or pair is None:
                continue
            d[i][j], p[i][j], text[i][j], hover[i][j] = _pair_cell(pair, row, column, i > j)
    cells = {"lower": d, "upper": p, "text": text, "hover": hover, "lower_scale": "d"}
    return {
        "names": [str(c) for c in names],
        PAIRED_PANEL: _paired_panel(lookup, names),
        CELL_PANEL: cells,
        "alpha": ALPHA,
        "cap": D_CAP,
    }


# A cell of the randomization panel: its d (lower-left), its shade of p (upper-right), its
# text and hover.
_Cell = tuple[float | None, float | None, str, str]


def _pair_cell(pair: Any, row: Any, column: Any, lower: bool) -> _Cell:
    """The cell of ``row`` and ``column`` in the randomization panel: d in the ``lower``
    triangle, the corrected p above, or the mark of two conditions normalised to different
    controls."""
    if pair.status == APART:  # normalised to different controls
        hover = f"{row} and {column}: normalised to different controls, {APART}"
        return (0.0, None, APART_MARK, hover) if lower else (None, 0.0, "–", hover)
    if lower:
        return _d_cell(pair, row, column)
    return _q_cell(pair, row, column)


def _d_cell(pair: Any, row: Any, column: Any) -> _Cell:
    """A lower-left cell: Cohen's d of ``row`` minus ``column``."""
    value = pair.d if pair.first == row else -pair.d
    d = _number(value, 3)
    apart = pair.shared_repeats == 0
    text = "–" if d is None else f"{value:+.2f}" + ("†" if apart else "")
    # A cell without a value is still drawn, at the middle colour, to show "–".
    d = 0.0 if d is None else d
    mine, theirs = (pair.observations, pair.second_observations)
    if pair.first != row:
        mine, theirs = theirs, mine
    hover = f"{row} minus {column}: Cohen's d {text} ({mine} vs {theirs} observations)" + (
        "; imaged in different repeats, so d holds the batch too" if apart else ""
    )
    return d, None, text, hover


def _q_cell(pair: Any, row: Any, column: Any) -> _Cell:
    """An upper-right cell: the randomization test's corrected p, the paired t-test's p in
    its hover."""
    q = float(pair.q)
    apart = pair.shared_repeats == 0
    p = round(p_shade(q), 3) if np.isfinite(q) else 0.0
    text = "–" if not np.isfinite(q) else (format_p(q) + ("†" if apart else ""))
    if pair.status == UNRESOLVED:
        text = UNRESOLVED_MARK
    paired = (
        f"; the paired t-test on {pair.shared_repeats} repeats' means gives p "
        f"{format_p(float(pair.p_paired))}"
        if np.isfinite(float(pair.p_paired))
        else ""
    )
    hover = (
        f"{row} and {column}: randomization test on d, p {format_p(float(pair.p))},"
        f" adjusted p {format_p(q)} (Benjamini-Hochberg over the pairs){paired}"
        + ("; imaged in different repeats, so the batch is in it" if apart else "")
        if np.isfinite(q)
        else f"{row} and {column}: not tested ({pair.status})"
    )
    if pair.status == UNRESOLVED:
        # Tested, without a p: "unresolved", as its "?" says (review of #681).
        reason = UNRESOLVED.removeprefix("numerically unresolved: ")
        hover = f"{row} and {column}: unresolved ({reason})"
    return None, p, text, hover


def _paired_panel(lookup: dict, names: list[Any]) -> dict[str, Any]:
    """The paired t-test on the repeats' means: uncorrected p in the lower-left triangle, the
    adjusted p of the report's table above (``plots_pairwise.with_reported``)."""
    n = len(names)
    lower = [[None] * n for _ in range(n)]
    upper = [[None] * n for _ in range(n)]
    text = [[""] * n for _ in range(n)]
    hover = [[""] * n for _ in range(n)]
    for i, row in enumerate(names):
        for j, column in enumerate(names):
            pair = lookup.get((row, column)) or lookup.get((column, row))
            if i == j or pair is None:
                continue
            value, text[i][j], words = paired_square(pair, i > j)
            target = lower if i > j else upper
            target[i][j] = round(p_shade(value), 3) if np.isfinite(value) else 0.0
            if not np.isfinite(value):  # why there is no p, never "not significant" (#90)
                hover[i][j] = f"{row} and {column}: {words}"
                continue
            what = "p, uncorrected" if i > j else "adjusted p of the report's table"
            hover[i][j] = (
                f"{row} and {column}: paired t-test on {pair.shared_repeats} repeats' means "
                f"({pair.paired_values}), {what} {text[i][j]}"
            )
    return {"lower": lower, "upper": upper, "text": text, "hover": hover, "lower_scale": "p"}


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


def _one_column(spec: dict[str, Any], repeats: list[str]) -> dict[str, Any]:
    """``spec`` with one column for each condition: its repeats from left to right, always in the
    same order (``repeats``), with the median and quartiles of all its values."""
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
    points["cluster"], points["alone"] = [int(c) for c in owner], alone
    return {**spec, "clusters": merged, "one_column": True}


def caption_lines(figure: Any) -> list[str]:
    """The clauses of the static figure's title, with what hovering a point gives."""
    lines = [line.strip() for line in getattr(figure, "caption", "").split("\n") if line.strip()]
    if len(lines) > 1:
        lines[1] += "; hover for its repeat, well and field"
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
                "conditions": [
                    {
                        "name": "all fields" if c is None else str(c),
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
                spec = _one_column(spec, sorted({str(r) for r in summaries[REPEAT_COLUMN]}))
            specs.append(spec)
    return specs
