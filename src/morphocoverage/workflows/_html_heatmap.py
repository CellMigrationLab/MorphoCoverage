"""The heatmap of the HTML report's "Do the features differ between conditions?" (private;
``html_report``): Cohen's d of every feature and condition against the control, as an SVG, with the
discovery's gates marked and its legend.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np

from .._statistics_roles import DIFFERS, P_UNPAIRED
from .._too_few import TOO_FEW
from .._unequal_words import HOW_COUNTED, unequal_words
from .._unpaired_declared import declared_unpaired
from .._wording import count, p_value, shortened, unpaired_code
from ..plots_overview import Grid, features_figure, is_written
from ..plots_pairwise import D_CAP, HIGHER, LOWER, MIDDLE
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.legend_text import same_number, same_text, where, without_repeats
from ._html_data import json_island
from ._html_render import legend_box, legend_line
from ._html_similar import Clusters
from ._html_static import heatmap_text, legend_text, marks_text, printed
from .answers.conditions import TEXT
from .answers.words import capital


def _colour(d: float) -> tuple[str, str]:
    """The fill for ``d`` and a text colour that reads on it."""
    if not np.isfinite(d):
        return "#f0efec", "#52514e"
    share = min(abs(d), D_CAP) / D_CAP
    pole = LOWER if d < 0 else HIGHER
    rgb = [round(m + (p - m) * share) for m, p in zip(MIDDLE, pole, strict=True)]
    text = "#ffffff" if share > 0.55 else "#0b0b0b"
    return "#" + "".join(f"{v:02x}" for v in rgb), text


# The longest name the heatmap writes in full; the cell's hover and the CSV hold it whole.
HEATMAP_NAME = 30
# A row has more room than a slanted column.
ROW_NAME = 60


def _label(x: float, y: float, name: Any, css: str, extra: str, most: int = HEATMAP_NAME) -> str:
    """A heatmap label, cut to ``most`` characters, the full name on hover."""
    full = html.escape(str(name))
    return (
        f'<g><title>{full}</title><text class="{css}" x="{x}" y="{y}"{extra}>'
        f"{html.escape(shortened(name, most))}</text></g>"
    )


def heatmap(
    discovery: Any,
    conditions: list[Any],
    many: str = "cells",
    order: str = "",
    clusters: Clusters | None = None,
    folder: Path | None = None,
    data: Sequence[tuple[str, str]] = (),
) -> str:
    """Cohen's d of every feature (best-ranked first) and condition against the control, as
    an SVG at a readable size that scrolls sideways rather than shrinks: the features are the
    rows, or the conditions when there are more of them than features (owner, 2026-10-05);
    the control has a grey column of its own, when it is the same for all;
    ● a candidate of the screen (``many``: the word for the observations),
    ✓ also confirmed across repeats; ``order``: the key's line on it. With ``clusters`` the
    page's script draws it instead, small, with a switch between this order and the clustered
    one (``_html_similar_script``). Its text for a figure legend is in its
    legend; its static figures, saved in ``folder``, and its ``data`` are under it. Empty without
    tests."""
    if discovery is None or discovery.tests is None or not len(discovery.tests):
        return ""
    tests = discovery.tests
    if not np.isfinite(tests["d"].astype(float)).any():
        return f'<p class="note">{TEXT.heatmap["none"]}</p>'
    features = list(discovery.ranking["feature"])
    present = set(tests["condition"])
    columns = [c for c in conditions if c in present] or sorted(present, key=str)
    control = _control(tests)
    against = control[0] if control else "its control"
    condition_title = f"condition, against {html.escape(against)}"
    feature_title = "feature, best-ranked first"
    transposed = len(columns) > len(features)
    best: list[int | None] = [*[None for _ in control], *range(len(columns))]
    across = [against if c is None else columns[c] for c in best]
    rows, cols = (across, features) if transposed else (features, across)
    titles = (condition_title, feature_title) if transposed else (feature_title, condition_title)
    lookup = {(r.feature, r.condition): r for r in tests.itertuples()}
    svg = _grid(rows, cols, titles, (transposed, best, against), lookup)
    # Scrolls sideways at its own size instead of shrinking to the page (owner, 2026-10-05).
    drawn = f'<div class="heatmap-scroll">{svg}</div>'
    said = [[_said(lookup.get((f, c)), f, c) for c in columns] for f in features]
    order_of = None if transposed else clusters
    if order_of is not None:
        drawn = _switched(drawn, said, features, columns, (order_of, best, against))
    how = [] if order_of is None else [order_of.legend(many, columns)]
    under = ""
    if folder is not None:
        made = _static(said, features, (columns, best, against), transposed, order_of)
        under = printed(made, folder, data)
        paper = _legend_text(discovery, against, many, order_of, columns, _marks(svg))
        order += legend_text(html.escape(paper))
    return drawn + _key(discovery, svg, html.escape(against), many, order, *how) + under


def _squares_drawn(
    rows: Sequence[Any],
    columns: int,
    start: tuple[float, float],
    against: str,
    said: Callable[[int, int], Any],
) -> str:
    """The rows of a heatmap from its corner ``start``: each name, then its squares; ``said`` gives
    one's content by its row and column, ``None`` in the control's place (``against``: its name)."""
    left, top = start
    parts = []
    for i, name in enumerate(rows):
        y = top + i * _CELL_H
        at = left - 8, y + _CELL_H / 2 + 4
        parts.append(_label(*at, name, "hm-row", ' text-anchor="end"', ROW_NAME))
        for j in range(columns):
            corner, held = (left + j * _CELL_W, y), said(i, j)
            parts.append(
                _control_square(against, corner) if held is None else _square(held, corner)
            )
    return "".join(parts)


def _grid(
    rows: list[Any],
    cols: list[Any],
    titles: tuple[str, str],
    held: tuple[bool, list[int | None], str],
    lookup: dict[tuple[Any, Any], Any],
) -> str:
    """The SVG of the heatmap: a square for each of ``lookup``'s tests, grey for the control.
    ``held``: whether the conditions are the rows, their order (``None``: the control) and the
    control's name."""
    transposed, best, against = held
    left, top, parts = _frame(rows, cols, titles)

    def said(i: int, j: int) -> Any:
        if best[i if transposed else j] is None:
            return None
        named = (cols[j], rows[i]) if transposed else (rows[i], cols[j])
        return _said(lookup.get(named), *named)

    drawn = _squares_drawn(rows, len(cols), (left, top), against, said)
    return "".join(parts) + drawn + "</svg>"


def _control(tests: Any) -> list[str]:
    """The one control of every condition, by its name; none when they have several."""
    named = tests["control_condition"].dropna() if "control_condition" in tests else []
    controls = {str(c) for c in named}
    return list(controls) if len(controls) == 1 else []


def _marks(svg: str) -> str:
    """The marks that the squares of ``svg`` hold."""
    return "".join(mark for mark in "●✓–" if f"{mark}</text>" in svg)


def _legend_text(
    discovery: Any,
    against: str,
    many: str,
    clusters: Clusters | None,
    conditions: list[Any],
    marks: str,
) -> str:
    """The text for a figure legend; ``clusters``: of the clustered order, when it is drawn;
    ``marks``: those that the figure draws."""
    clustered = "" if clusters is None else clusters.words(conditions)
    if against != "its control":
        clustered = f"{TEXT.legends['grey'].format(control=against)} {clustered}".rstrip()
    test = "Welch's t-test" if _unpaired(discovery) else "paired t-test"
    tests = discovery.tests
    kinds = tests.loc[tests["d"].notna(), "normalised"].astype(bool)
    divided = where(discovery.settings) if kinds.any() else ""
    divided += TEXT.legends["raw for some"] if divided and not kinds.all() else ""
    repeats = _repeats(discovery, "biological repeat", "n = ")
    same = same_text(same_number(tests["balanced"].astype(bool)), many)
    written = is_written(discovery.tests["feature"].nunique(), len(conditions))
    settings, absent = discovery.settings, TEXT.legends["not tested"]
    if settings.get("repeat_col") is None:  # not for lack of repeats
        absent = without_repeats(settings)
    said = marks_text(many, marks, f"a two-sided {test}", repeats, absent)
    return heatmap_text(many, against, divided, said, clustered, same, written)


def _static(
    said: list[list[tuple[float, str, str]]],
    features: list[Any],
    shown: tuple[list[Any], list[int | None], str],
    transposed: bool,
    clusters: Clusters | None,
    stem: str = "heatmap",
    first: str = "Best-ranked first",
) -> dict[str, tuple[Any, str]]:
    """The static heatmap, best-ranked first and, with ``clusters``, clustered, by file name
    (from ``stem``; ``first``: what the first order is);
    ``shown``: the conditions, their order (``None``: the control, without a value) and the
    control's name."""
    columns, best, control = shown
    names = [str(f) for f in features]

    def grid(rows: Sequence[int], cols: Sequence[int | None]) -> Grid:
        held = [[(np.nan, "") if c is None else said[r][c][:2] for c in cols] for r in rows]
        d = np.array([[square[0] for square in row] for row in held], dtype=float)
        text = np.array([[square[1] for square in row] for row in held], dtype=object)
        down = [names[r] for r in rows]
        across = [control if c is None else str(columns[c]) for c in cols]
        return Grid(across, down, d.T, text.T) if transposed else Grid(down, across, d, text)

    figures = {stem: (features_figure(grid(range(len(names)), best)), first)}
    if clusters is not None:
        made = clusters.data(features, columns, best)
        ordered = grid(made["rows"], made["cols"])
        drawn = features_figure(ordered, made["tree"], made["above"], made["cuts"])
        figures[f"{stem}_clustered"] = drawn, "Clustered"
    return figures


def _unpaired(discovery: Any) -> bool:
    """Whether the design is declared unpaired, so ✓ reads Welch's t-test."""
    return declared_unpaired(unpaired_code(getattr(discovery, "settings", None)))


def _repeats(discovery: Any, word: str, n: str = "") -> str:
    """How many repeats the test across them reads (``n``: before the number), of all the
    conditions that have one; without the number of an unpaired design, whose two sides differ;
    empty when no condition has enough."""
    if _unpaired(discovery):
        return f"the {word}s"
    held = discovery.tests["repeats"]
    held = held[held >= MIN_REPEATS]
    if held.empty:
        return ""
    low, high = int(held.min()), int(held.max())
    return n + (count(high, word) if low == high else f"{low} to {count(high, word)}")


def _key(
    discovery: Any, svg: str, against: str, many: str, order: str, *more: tuple[str, str]
) -> str:
    """The heatmap's legend, of the marks that ``svg`` holds, then the sections ``more``."""
    tests = discovery.tests
    unpaired = _unpaired(discovery)
    few = TEXT.heatmap["alone"] if (tests["status"] == TOO_FEW).any() else ""
    marks = _marks(svg)
    said = (_repeats(discovery, "repeat"), unpaired, few)
    warning = unequal_words(tests["few_repeats"], many) if "few_repeats" in tests else ""
    counted = (
        # No repeat holds a condition and its control: the whole table is compared.
        ""
        if discovery.settings.get("repeat_col") is None
        else html.escape(HOW_COUNTED.format(many=many, control="the control")),
        html.escape(warning),
    )
    return _legend(against, counted, said, (marks, order), more)


# The control's squares, as in the static figure.
GREY = "#dcdcdc"
# A heatmap square's width and height.
_CELL_W, _CELL_H = 72, 24
# The room one character of an axis's title takes (``hm-axis``: 13 px, semi-bold).
_TITLE_CHAR = 7.5


def _frame(
    rows: list[Any],
    cols: list[Any],
    titles: tuple[str, str],
    what: str = TEXT.heatmap["picture"],
) -> tuple[int, int, list[str]]:
    """The heatmap's left and top margins and its start: the SVG element, the axes' titles
    (``titles``: the rows', the columns') and the column labels."""
    row_title, col_title = titles
    # The column labels slant up to the right: room above and beside for the longest, and
    # for each axis's title (the rows' turned up its left side). With few rows or columns the
    # picture is as long as the title, which is moved to stay whole inside it.
    longest = max(len(shortened(c, HEATMAP_NAME)) for c in cols)
    title = 22
    left = title + 10 + 7 * max(len(shortened(r, ROW_NAME)) for r in rows)
    top = title + 24 + round(4.2 * longest)
    half_y, half_x = (4 + _TITLE_CHAR * len(html.unescape(t)) / 2 for t in titles)
    width = max(left + _CELL_W * len(cols) + 10 + round(5.8 * longest), ceil(2 * half_x))
    height = max(top + _CELL_H * len(rows) + 10, ceil(2 * half_y))
    middle_x = min(max(left + _CELL_W * len(cols) / 2, half_x), width - half_x)
    middle_y = min(max(top + _CELL_H * len(rows) / 2, half_y), height - half_y)
    parts = [
        (
            f'<svg class="heatmap" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" '
            f'aria-label="{html.escape(what)}">'
        ),
        (f'<text class="hm-axis" x="{middle_x}" y="16" text-anchor="middle">{col_title}</text>'),
        (
            f'<text class="hm-axis" x="16" y="{middle_y}" text-anchor="middle" '
            f'transform="rotate(-90 16 {middle_y})">{row_title}</text>'
        ),
    ]
    for j, name in enumerate(cols):
        x = left + j * _CELL_W + _CELL_W / 2
        parts.append(_label(x, top - 8, name, "hm-col", f' transform="rotate(-35 {x} {top - 8})"'))
    return left, top, parts


def _square(said: tuple[float, str, str], corner: tuple[float, float]) -> str:
    """One heatmap square at ``corner`` (x, y), of what ``_said`` gives: d coloured, its mark (● a
    candidate, ✓ also confirmed) and its p-values on hover; "–" without a test."""
    x, y = corner
    d, shown, tip = said
    fill, ink = _colour(d)
    return (
        f'<g><title>{html.escape(tip)}</title><rect x="{x + 1}" y="{y + 1}" '
        f'width="{_CELL_W - 2}" height="{_CELL_H - 2}" rx="3" fill="{fill}"/>'
        f'<text x="{x + _CELL_W / 2}" y="{y + _CELL_H / 2 + 4}" text-anchor="middle" '
        f'fill="{ink}" class="hm-cell">{shown}</text></g>'
    )


def _control_square(control: str, corner: tuple[int, int]) -> str:
    """The control's own square at ``corner`` (x, y): grey, without a value."""
    x, y = corner
    return (
        f'<g><title>{html.escape(control)}: the control</title><rect x="{x + 1}" y="{y + 1}" '
        f'width="{_CELL_W - 2}" height="{_CELL_H - 2}" rx="3" fill="{GREY}"/></g>'
    )


def _said(row: Any, feature: Any, condition: Any) -> tuple[float, str, str]:
    """A square's d, its text (d and its mark) and what it says on hover."""
    d = float(row.d) if row is not None and row.d == row.d else float("nan")
    mark = ""
    if row is not None and bool(row.confirmed):  # with a candidate, or alone (#788)
        mark = " ✓"
    elif row is not None and bool(row.passes):
        mark = " ●"
    shown = "–" if not np.isfinite(d) else f"{d:+z.2f}"
    tip = f"{feature}, {condition}: d {shown}"
    if row is not None and np.isfinite(row.p_cells):
        tip += f"; p, randomization test {p_value(row.p_cells)}"
    p_repeats = getattr(row, P_UNPAIRED, getattr(row, "p_paired", np.nan))
    if np.isfinite(p_repeats):
        tip += f"; p, repeats {p_value(p_repeats)}"
    return d, shown + mark, tip


def _switched(
    static: str,
    said: list[list[tuple[float, str, str]]],
    features: list[Any],
    columns: list[Any],
    order: tuple[Clusters, list[int | None], str],
    names: Sequence[str] = ("Best first", "Clustered"),
) -> str:
    """The heatmap that the page's script draws from its squares (``said``), with the switch of
    its ``order`` (the clustered one, the conditions' own, and the control's name), named by
    ``names``; ``static`` stays without the script."""
    clusters, best, control = order
    data = {
        "features": [str(f) for f in features],
        "conditions": [str(c) for c in columns],
        "d": [[round(d, 3) if np.isfinite(d) else None for d, _, _ in row] for row in said],
        "text": [[text for _, text, _ in row] for row in said],
        "hover": [[tip for _, _, tip in row] for row in said],
        "cap": D_CAP,
        "control": control,
        **clusters.data(features, columns, best),
    }
    buttons = "".join(
        f'<button type="button" data-value="{key}" aria-pressed="{pressed}">{name}</button>'
        for key, name, pressed in (
            ("best", names[0], "true"),
            ("clustered", names[1], "false"),
        )
    )
    return (
        '<div class="viz hm-viz"><div class="controls" hidden><span class="seg" role="group" '
        f'aria-label="Order of the features">{buttons}</span>'
        '<button type="button" class="dl full">Enlarge</button></div>'
        f'<div class="static">{static}</div><div class="hm-plot"></div>'
        f'<script type="application/json" class="hm-data">{json_island(data)}</script></div>'
    )


def _legend(
    against: str,
    counted: tuple[str, str],
    paired: tuple[str, bool, str],
    drawn: tuple[str, str],
    more: tuple[tuple[str, str], ...] = (),
) -> str:
    """The heatmap's legend: which test each value and mark comes from (owner, 2026-10-02).
    ``against``: the control; ``counted``: how the {many} count and the warning of very small
    repeats; ``paired``: ``3 repeats``, whether the design is declared unpaired,
    so ✓ reads Welch's t-test, and when ✓ stands without the screen (too few values); ``drawn``:
    the marks drawn, the only ones explained, and how the features are ranked; ``more``: the
    sections after it."""
    marks, order = drawn
    repeats, unpaired, few = paired
    test = "Welch's t-test (unpaired design)" if unpaired else "the paired t-test"
    said = DIFFERS if unpaired else "reproducible"
    blue, red = (f'<span class="hm-key" style="background:{c}"></span>' for c in _POLES)
    colours = TEXT.heatmap["colours"].format(against=against, cap=f"{D_CAP:g}")
    lines = [legend_line(blue + red, colours)]
    if against != "its control":
        grey = f'<span class="hm-key" style="background:{GREY}"></span>'
        lines.append(legend_line(grey, TEXT.heatmap["grey"].format(against=against)))
    passed = TEXT.heatmap["✓"].format(test=test, repeats=repeats, alone=few)
    explained = {
        "●": TEXT.heatmap["●"],
        "✓": f"<strong>{capital(said)}:</strong> {passed}",
        "–": "Not tested." if not few else TEXT.heatmap["few"],
    }
    lines += [legend_line(mark, explained[mark]) for mark in marks]
    how, warning = counted
    first = f"<p>{TEXT.heatmap['squares'].format(against=against, how=how)}</p>"
    first += f"<p>⚠️ {warning}</p>" if warning else ""
    # Said in sight, as the legend is closed at first (owner, 2026-12-29).
    named = {"●": "● candidate (exploratory)", "✓": f"✓ {said}", "–": "– not tested"}
    seen = " · ".join([TEXT.heatmap["number"], *(named[mark] for mark in marks)])
    box = legend_box((TEXT.heatmap["question"], first + "".join(lines)), *more, more=order)
    return f'<p class="note">{seen}</p>{box}'


_POLES = tuple(f"rgb{pole}" for pole in (LOWER, HIGHER))
