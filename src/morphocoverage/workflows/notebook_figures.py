"""The example notebook's figures (ADR 0014 S5: thin notebooks; display only, nothing is computed).

Each returns a ``matplotlib.figure.Figure`` built without pyplot, as ``plots`` does, so a cell
shows it with ``display`` once: the design effect per group (``design_effect_figure``), how
often ``k`` random fields preserved each criterion (``reliability_figure``), effort against risk
per rule family (``frontier_figures``), the evidence a live session saw after each field
(``live_trace_figure``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .._wording import percent
from ..retrospective.frontier import FrontierResult
from ..retrospective.reliability import ReliabilityResult
from ..sampling_unit.variability import FOVVariability
from .live import LiveUpdate
from .retrospective import Benchmark


def design_effect_figure(variability: FOVVariability, *, title: str) -> Figure:
    """One bar per analysis group: how much larger the variance of the mean is when fields,
    not random objects, are the sampling unit (1: fields behave like random objects)."""
    table = variability.groups.dropna(subset=["design_effect"])
    labels = table[list(variability.group_cols)].astype(str).agg(" / ".join, axis=1)
    figure = Figure(figsize=(10, 3.5))
    ax = figure.subplots()
    ax.bar(labels, table["design_effect"], color="#4C72B0")
    ax.axhline(1, color="0.3", lw=1, ls="--", label="fields behave like random objects")
    ax.set_ylabel("design effect")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=90)
    ax.legend(frameon=False)
    figure.tight_layout()
    return figure


def reliability_figure(reliability: ReliabilityResult, *, reference: float = 0.9) -> Figure:
    """How often ``k`` random fields preserved each declared criterion in held-back fields:
    one thin line per group, the median across groups in bold."""
    curve = reliability.curve
    criteria = list(dict.fromkeys(curve["criterion"]))
    figure = Figure(figsize=(5 * len(criteria), 3.5))
    axes = np.atleast_1d(figure.subplots(1, len(criteria), sharey=True))
    for ax, criterion in zip(axes, criteria):
        rows = curve[curve["criterion"] == criterion]
        for _, group in rows.groupby(list(reliability.group_cols)):
            ax.plot(group["fovs"], group["preserved"], color="0.75", lw=0.8)
        median = rows.groupby("fovs")["preserved"].median()
        ax.plot(median.index, median.values, color="#C44E52", lw=2.5, marker="o", label="median")
        ax.axhline(reference, color="0.3", lw=1, ls="--", label=percent(reference))
        ax.set_title(criterion, fontsize=9)
        ax.set_xlabel("random fields acquired")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("share of draws that preserved it")
    axes[0].legend(frameon=False, loc="lower right")
    figure.tight_layout()
    return figure


def _frontier_figure(frontier: FrontierResult, *, alphas: Sequence[float], title: str) -> Figure:
    """Effort against the risk of stopping too early, one line per rule family across its
    settings."""
    figure = Figure(figsize=(6.5, 4))
    ax = figure.subplots()
    for family, rows in frontier.curve.groupby("family", sort=False):
        rows = rows.sort_values("effort")
        ax.plot(rows["effort"], rows["risk"], marker="o", ms=3, label=family)
    for alpha in alphas:
        ax.axhline(alpha, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel("fields acquired (mean over replays)")
    ax.set_ylabel("risk of stopping too early")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return figure


def frontier_figures(bench: Benchmark, *, alphas: Sequence[float] = (0.05, 0.10)) -> list[Figure]:
    """One effort-against-risk figure per criterion of the benchmark, titled by it."""
    return [
        _frontier_figure(frontier, alphas=alphas, title=criterion)
        for criterion, frontier in bench.frontiers.items()
    ]


def live_trace_figure(
    updates: Sequence[LiveUpdate], *, quantity: str, threshold: float, title: str
) -> Figure:
    """The evidence each rule saw after every field, and where it first said stop (circled)."""
    rows = [
        {
            "rule": r.strategy,
            "fovs": r.n_fovs,
            "value": r.evidence.value(quantity),
            "stop": r.decision is not None and r.decision.value == "stop",
        }
        for u in updates
        for r in u.results
    ]
    trace = pd.DataFrame(rows)
    figure = Figure(figsize=(7, 3.5))
    ax = figure.subplots()
    for rule, rule_rows in trace.groupby("rule", sort=False):
        ax.plot(rule_rows["fovs"], rule_rows["value"], marker="o", ms=3, label=rule)
        first = rule_rows[rule_rows["stop"]].head(1)
        ax.scatter(first["fovs"], first["value"], s=90, facecolors="none", edgecolors="k")
    ax.axhline(threshold, color="0.3", lw=1, ls="--", label=f"threshold {threshold}")
    ax.set_xlabel("fields acquired")
    ax.set_ylabel(quantity)
    ax.set_title(title + "  (circle: first stop)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return figure
