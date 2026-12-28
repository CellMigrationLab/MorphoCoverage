"""The small figures of "Did I image enough?": how many results are stable against the number of
fields, one for each condition, drawn as SVG (private; ``_html_answers``).

The curves are ``ResultAnswers.curve``: calculated from the fields imaged (the variance falls with
1 / fields), measured nowhere else.
"""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd

from ..sampling_unit import result_rules as rules
from ._html_render import legend_line

# With more conditions than this, one figure for all their results.
FIGURES_AT_MOST = 8
# The numbers of fields calculated for a figure, at most.
_STEPS = 40
_W, _H, _LEFT, _RIGHT, _TOP, _BOTTOM = 310, 200, 44, 300, 14, 164


def _steps(have: float) -> np.ndarray:
    """The numbers of fields drawn: each whole number from 1 to twice the fields imaged, at
    most ``_STEPS`` of them, and the fields imaged."""
    last = max(2.0 * have, 4.0)
    return np.unique(np.round(np.append(np.linspace(1, last, min(_STEPS, int(last))), have), 6))


def _figure(name: str, stable: pd.Series, results: int, have: float) -> str:
    """One figure: how many of the ``results`` are stable (``stable``), the fields in each well
    as index."""
    fields = stable.index.to_numpy(dtype=float)
    low, high = 1.0, fields[-1]

    def x(value: float) -> float:
        return _LEFT + (value - low) / max(high - low, 1e-9) * (_RIGHT - _LEFT)

    def y(value: float) -> float:
        return _BOTTOM - value / results * (_BOTTOM - _TOP)

    points = " ".join(f"{x(f):.0f},{y(v):.1f}" for f, v in stable.items())
    now = float(stable.loc[have])
    parts = [
        f'<path d="M{_LEFT} {_BOTTOM}H{_RIGHT}M{_LEFT} {_TOP}V{_BOTTOM}" stroke="var(--border)"/>',
        (
            f'<path d="M{x(have):.0f} {_TOP}V{_BOTTOM}" stroke="var(--text)" '
            'stroke-dasharray="4 3" fill="none"/>'
        ),
        f'<polyline points="{points}" fill="none" stroke="var(--link)" stroke-width="2.5"/>',
        f'<circle cx="{x(have):.0f}" cy="{y(now):.1f}" r="4.5" fill="var(--link)"/>',
    ]
    for value in dict.fromkeys((0, round(results / 2), results)):
        parts.append(f'<text x="38" y="{y(value) + 4:.0f}" text-anchor="end">{value}</text>')
    for value in dict.fromkeys(float(f"{v:.0f}") for v in (low, have, high)):
        parts.append(f'<text x="{x(value):.0f}" y="180" text-anchor="middle">{value:.0f}</text>')
    said = f"With your {_have(have)} fields: {now:.0f} of {results} stable"
    return (
        f'<figure class="rep"><figcaption><strong>{html.escape(name)}</strong><br>{said}'
        f'</figcaption><svg viewBox="0 0 {_W} {_H}" role="img" '
        f'aria-label="{html.escape(f"{name}: {said}")}">{"".join(parts)}'
        '<text x="172" y="196" text-anchor="middle">fields in each well</text></svg></figure>'
    )


def _have(fields: float) -> str:
    """The fields in each well: a mean over wells is ``about 7``."""
    return f"{fields:.0f}" if float(fields).is_integer() else f"about {fields:.0f}"


def moves_figures(answers: Any, judged: pd.DataFrame) -> tuple[str, list[str]]:
    """The figures of the results ``judged`` and the lines of their legend; empty when no
    result has a number to draw."""
    drawn = judged[np.isfinite(judged["moves_by_expected"]) & (judged["fields_per_well"] > 0)]
    if drawn.empty:
        return "", []
    have = float(drawn["fields_per_well"].median())
    curve = answers.curve(_steps(have)).merge(
        drawn[["feature", "kind", "condition", "stable_limit"]],
        on=["feature", "kind", "condition"],
    )
    curve["stable"] = curve["moves_by_expected"] <= curve["stable_limit"]
    if curve["condition"].nunique() > FIGURES_AT_MOST:
        curve = curve.assign(condition="All conditions")
    figures = [
        _figure(
            str(name),
            rows.groupby("fields")["stable"].sum(),
            int(rows.groupby("fields").size().max()),
            have,
        )
        for name, rows in curve.groupby("condition", sort=False)
    ]
    mark = '<svg viewBox="0 0 22 10" aria-hidden="true">{}</svg>'
    line = mark.format('<path d="M1 5H21" stroke="var(--link)" stroke-width="2.5"/>')
    dashed = mark.format('<path d="M11 0V10" stroke="var(--text)" stroke-dasharray="3 2"/>')
    many = "features" if judged["kind"].ne("whole table").any() else "whole tables"
    legend = [
        legend_line(line, f"How many of your {many} give a stable result with that many fields."),
        legend_line(
            dashed, "The fields that you have now. Right of it: what more fields would bring."
        ),
        legend_line(
            "",
            f"Stable: other fields would move the result by {rules.STABLE_SD:g} SD or less, or by "
            "a fifth of the difference or less. SD: the spread of the cells of both conditions.",
        ),
        legend_line("", "The fields are counted in every well of every repeat."),
    ]
    return f'<div class="reps">{"".join(figures)}</div>', legend


__all__ = ["moves_figures"]
