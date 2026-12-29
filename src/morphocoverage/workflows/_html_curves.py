"""The small figures of "Did I image enough?": how much each result moves with the number of
fields, one for each condition, drawn as SVG (private; ``_html_answers``).

The curves are ``ResultAnswers.curve``: calculated from the fields imaged (the variance falls with
1 / fields), measured nowhere else.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._wording import percent
from ..plots_overview import moves_figure
from ..sampling_unit import result_rules as rules
from ._html_render import legend_line
from ._html_static import legend_text, moves_text, printed
from .answers.words import Words

# With more conditions than this, one figure for all: the thin lines are then all the results.
FIGURES_AT_MOST = 8
# Thin lines of one figure; beyond, evenly spaced among them by size.
_LINES = 60
# The colour of the line under which a result is stable.
_LIMIT = "#c2410c"
_CLEAR = 'stroke="var(--surface)" stroke-width="4" paint-order="stroke"'
_W, _H, _LEFT, _RIGHT, _TOP, _BOTTOM = 320, 200, 56, 308, 14, 164


def _steps(have: float, needed: pd.Series) -> np.ndarray:
    """The numbers of fields drawn: from 1 to twice the fields imaged, or to the most that a
    result needs, so that its curve reaches the line."""
    most = max(2 * have, 2.0, needed[np.isfinite(needed)].max() if needed.notna().any() else 0)
    return np.unique(np.concatenate([np.geomspace(1.0, most, 32), [have]]))


def _label(value: float) -> str:
    return f"{value:.0f}" if value >= 1 or value == 0 else f"{value:.1f}"


def _figure(name: str, lines: pd.DataFrame, have: float, top: float, place: str) -> str:
    """One figure: a line for each result (columns), the fields in each well as index."""
    fields = lines.index.to_numpy(dtype=float)
    low, high = fields[0], fields[-1]

    def x(value: float) -> float:
        return _LEFT + (value - low) / max(high - low, 1e-9) * (_RIGHT - _LEFT)

    def y(value: float) -> float:
        return _BOTTOM - min(value, top) / top * (_BOTTOM - _TOP)

    def path(values: pd.Series, style: str) -> str:
        points = " ".join(f"{x(f):.0f},{y(v):.1f}" for f, v in zip(fields, values, strict=True))
        return f'<polyline points="{points}" fill="none" {style}/>'

    stable = y(1.0)
    # The words stand on the side of the line that the curves leave free at their end.
    beside = stable + (13 if lines.iloc[-1].median() > 0.8 and _BOTTOM - stable > 14 else -5)
    parts = [
        (
            f'<path d="M{_LEFT} {stable:.1f}H{_RIGHT}" stroke="{_LIMIT}" stroke-width="1.5" '
            'fill="none"/>'
        ),
        (
            f'<path d="M{x(have):.0f} {_TOP}V{_BOTTOM}" stroke="var(--text)" '
            'stroke-dasharray="4 3" fill="none"/>'
        ),
        (
            '<text transform="translate(11 89) rotate(-90)" text-anchor="middle">'
            "movement (% of the limit)</text>"
        ),
    ]
    # Drawn last, so that no curve crosses the words.
    words = [
        f'<text class="n" x="{x(have) + 5:.0f}" y="24" {_CLEAR}>you have {_have(have)}</text>',
        (
            f'<text x="{_RIGHT}" y="{beside:.1f}" text-anchor="end" fill="{_LIMIT}" {_CLEAR}>'
            "stable below this line</text>"
        ),
    ]
    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50, 1e9) if top / s <= 5)
    for value in np.arange(0, top + 1e-9, step):
        parts.append(
            f'<text x="50" y="{y(value) + 4:.0f}" text-anchor="end">{percent(value)}</text>'
        )
    for value in dict.fromkeys(float(f"{v:.0f}") for v in (low, have, (have + high) / 2, high)):
        parts.append(
            f'<text x="{x(value):.0f}" y="180" text-anchor="middle">{_label(value)}</text>'
        )
    order = lines.iloc[-1].sort_values().index
    shown = order[np.unique(np.linspace(0, len(order) - 1, min(_LINES, len(order))).astype(int))]
    thin = 'stroke="var(--text-2)" stroke-opacity=".5" stroke-width="1"'
    parts += [path(lines[column], thin) for column in shown]
    if lines.shape[1] > 1:
        parts.append(path(lines.median(axis=1), 'stroke="var(--link)" stroke-width="2.5"'))
    said = html.escape(f"{name}: how much the result moves, against the fields {place}")
    return (
        f'<figure class="rep"><figcaption><strong>{html.escape(name)}</strong></figcaption>'
        f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="{said}">{"".join([*parts, *words])}'
        f'<text x="182" y="196" text-anchor="middle">fields {place}</text></svg></figure>'
    )


def _have(fields: float) -> str:
    """The fields in each well: a mean over wells is ``about 7``."""
    return f"{fields:.0f}" if float(fields).is_integer() else f"about {fields:.0f}"


def moves_figures(
    answers: Any, judged: pd.DataFrame, words: Words, folder: Path
) -> tuple[str, list[str], str]:
    """The figures of the results ``judged``, the lines of their legend and what is under them
    (``printed``, in ``folder``); empty when no result has a number to draw."""
    drawn = judged[np.isfinite(judged["moves_by_expected"]) & (judged["fields_per_well"] > 0)]
    if drawn.empty:
        return "", [], ""
    have = float(drawn["fields_per_well"].median())
    curve = answers.curve(_steps(have, drawn["fields_needed"])).merge(
        drawn[["feature", "kind", "condition", "stable_limit"]],
        on=["feature", "kind", "condition"],
    )
    # Against what is allowed for the result, so that a line under the limit is always "stable".
    curve["moves_by_expected"] /= curve["stable_limit"]
    if curve["condition"].nunique() > FIGURES_AT_MOST:
        curve = curve.assign(
            feature=curve["feature"].astype(str) + " " + curve["condition"].astype(str),
            condition="All conditions",
        )
    top = float(np.clip(1.05 * curve["moves_by_expected"].max(), 1.5, 50))
    panels = [
        (
            str(name),
            rows.pivot_table(
                index="fields", columns=["kind", "feature"], values="moves_by_expected"
            ),
        )
        for name, rows in curve.groupby("condition", sort=False)
    ]
    figures = [_figure(name, lines, have, top, words("{place}")) for name, lines in panels]
    static = moves_figure(panels, have, top, (words("fields {place}"), percent))
    named = {"movement_with_fields": (static, "How much each result moves")}
    under = printed(named, folder)
    line = '<svg viewBox="0 0 22 10" aria-hidden="true">{}</svg>'
    thin = line.format('<path d="M1 5H21" stroke="var(--text-2)" stroke-width="1"/>')
    thick = line.format('<path d="M1 5H21" stroke="var(--link)" stroke-width="2.5"/>')
    limit = line.format(f'<path d="M1 5H21" stroke="{_LIMIT}" stroke-width="1.5"/>')
    dashed = line.format('<path d="M11 0V10" stroke="var(--text)" stroke-dasharray="3 2"/>')
    one = (
        "feature"
        if curve["condition"].nunique() > 1 or judged["condition"].nunique() == 1
        else "result"
    )
    one = one if judged["kind"].eq("feature").any() else "embedding"
    legend = [legend_line(thin, f"One {one}.")]
    if len(drawn) > curve["condition"].nunique():
        legend.append(legend_line(thick, f"The middle {one} (median)."))
    legend += [
        legend_line(
            limit,
            f"100%, the most that a stable result may move: {rules.STABLE_SD:g} SD, or "
            f"{rules.SHARE_WORDS} of the difference when that is more.",
        ),
        legend_line(
            dashed, "The fields that you have now. Right of it: what more fields would bring."
        ),
    ]
    legend.append(legend_text(html.escape(moves_text(words, _have(have)))))
    return f'<div class="reps">{"".join(figures)}</div>', legend, under


__all__ = ["moves_figures"]
