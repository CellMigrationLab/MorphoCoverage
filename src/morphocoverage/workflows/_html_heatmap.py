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
from .._wording import change, count, p_value, shortened, unpaired_code
from ..plots_overview import Grid, features_figure, is_written
from ..plots_pairwise import D_CAP, HIGHER, LOWER, MIDDLE
from ..sampling_unit.contrast_across import NORMALISED
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..sampling_unit.legend_text import same_number, same_text, where, without_repeats
from ._html_data import json_island
from ._html_render import legend_box, legend_line
from ._html_similar import Clusters
from ._html_static import fold_text, heatmap_text, legend_text, marks_text, printed
from .answers.conditions import TEXT, tests_by_size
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


# Without a d the squares show the fold change, in full colour at this many times the control or one
# over it. Its texts are those of the heatmap of d with their own in place.
FULL_FOLD = 2
FOLD = {**TEXT.heatmap, **TEXT.heatmap_fold}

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


def _shown(discovery: Any, conditions: list[Any]) -> tuple[list[Any], bool]:
    """The conditions of the heatmap in their order, and whether it shows the fold changes, as no
    d is known; no condition when neither is."""
    tests = discovery.tests
    present = set(tests["condition"])
    if np.isfinite(tests["d"].astype(float)).any():
        return [c for c in conditions if c in present] or sorted(present, key=str), False
    if _unpaired(discovery) or not tests["change"].notna().any():
        return [], True
    return list(dict.fromkeys(tests_by_size(tests)["condition"])), True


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
    ✓ also confirmed across repeats; without any d, the fold change in its place, the largest
    conditions first; ``order``: the key's line on it. With ``clusters`` the
    page's script draws it instead, small, with a switch between this order and the clustered
    one (``_html_similar_script``). Its text for a figure legend is in its
    legend; its static figures, saved in ``folder``, and its ``data`` are under it. Empty without
    tests."""
    if discovery is None or discovery.tests is None or not len(discovery.tests):
        return ""
    tests = discovery.tests
    columns, fold = _shown(discovery, conditions)
    if not columns:
        return f'<p class="note">{TEXT.heatmap["none"]}</p>'
    said_of, texts = (_changed, FOLD) if fold else (_said, TEXT.heatmap)
    features = list(discovery.ranking["feature"])
    control = _control(tests)
    against = control[0] if control else "its control"
    condition_title = f"condition, against {html.escape(against)}{texts['first']}"
    feature_title = "feature, best-ranked first"
    transposed = len(columns) > len(features)
    best: list[int | None] = [*[None for _ in control], *range(len(columns))]
    across = [against if c is None else columns[c] for c in best]
    rows, cols = (across, features) if transposed else (features, across)
    titles = (condition_title, feature_title) if transposed else (feature_title, condition_title)
    lookup = {(r.feature, r.condition): r for r in tests.itertuples()}
    said = [[said_of(lookup.get((f, c)), f, c) for c in columns] for f in features]
    svg = _grid(rows, cols, titles, (transposed, best, against), (said, texts["picture"]))
    # Scrolls sideways at its own size instead of shrinking to the page (owner, 2026-10-05).
    drawn = f'<div class="heatmap-scroll">{svg}</div>'
    order_of = clusters if fold or not transposed else None
    if order_of is not None:
        turned = {"transposed": transposed}
        drawn = _switched(drawn, said, features, columns, (order_of, best, against), **turned)
    how = [] if order_of is None else [order_of.legend(many, columns, transposed)]
    under = ""
    if folder is not None:
        made = _static(said, features, (columns, best, against), transposed, order_of)
        under = printed(made, folder, data)
        paper = _legend_text(discovery, against, many, order_of, columns, _marks(svg), fold)
        order += legend_text(html.escape(paper))
    return drawn + _key(discovery, svg, html.escape(against), many, order, *how, fold=fold) + under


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
    squares: tuple[list[list[tuple[float, str, str]]], str],
) -> str:
    """The SVG of the heatmap: a square for each of ``squares`` (features by conditions, and what
    the picture is), grey for the control. ``held``: whether the conditions are the rows, their
    order (``None``: the control) and the control's name."""
    transposed, best, against = held
    said, picture = squares
    left, top, parts = _frame(rows, cols, titles, picture)

    def square(i: int, j: int) -> Any:
        feature, condition = (j, best[i]) if transposed else (i, best[j])
        return None if condition is None else said[feature][condition]

    drawn = _squares_drawn(rows, len(cols), (left, top), against, square)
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
    fold: bool,
) -> str:
    """The text for a figure legend; ``clusters``: of the clustered order, when it is drawn;
    ``marks``: those that the figure draws; ``fold``: it shows fold changes, not d."""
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
    settings, absent = discovery.settings, TEXT.legends["not tested"]
    if settings.get("repeat_col") is None:  # not for lack of repeats
        absent = without_repeats(settings)
    written = is_written(discovery.tests["feature"].nunique(), len(conditions))
    said = marks_text(many, marks, f"a two-sided {test}", repeats, absent, fold)
    if fold:
        return fold_text(against, said, clustered, written, FULL_FOLD)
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
        trees = made["tree"], made["above"]
        trees = trees[::-1] if transposed else trees
        drawn = features_figure(ordered, *trees, made["cuts"], transposed=transposed)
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
    discovery: Any,
    svg: str,
    against: str,
    many: str,
    order: str,
    *more: tuple[str, str],
    fold: bool = False,
) -> str:
    """The heatmap's legend, of the marks that ``svg`` holds, then the sections ``more``; ``fold``:
    it shows fold changes, not d."""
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
    if fold:
        raw = discovery.tests["paired_values"].ne(NORMALISED) & discovery.tests["change"].notna()
        order = (f"<p>{FOLD['raw']}</p>" if raw.any() else "") + order
        return _legend(against, ("", ""), said, (marks, order), more, FOLD)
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
    shown = "–" if not np.isfinite(d) else f"{d:+z.2f}"
    return d, *_with_tests(row, shown, f"{feature}, {condition}: d {shown}")


def _changed(row: Any, feature: Any, condition: Any) -> tuple[float, str, str]:
    """``_said`` for a square without a d: its change, and the place of a fold change on the colours
    of d. A difference in the unit of the feature has no colour."""
    moved, values = (np.nan, NORMALISED) if row is None else (float(row.change), row.paired_values)
    shown, place = change(moved, values), np.nan
    if values == NORMALISED and moved > 0:
        place = D_CAP * float(np.log(moved) / np.log(FULL_FOLD))
    return place, *_with_tests(row, shown, f"{feature}, {condition}: {shown}")


def _with_tests(row: Any, shown: str, tip: str) -> tuple[str, str]:
    """The text of a square with its mark, and its hover with its p-values."""
    mark = ""
    if row is not None and bool(row.confirmed):  # with a candidate, or alone (#788)
        mark = " ✓"
    elif row is not None and bool(row.passes):
        mark = " ●"
    if row is not None and np.isfinite(row.p_cells):
        tip += f"; p, randomization test {p_value(row.p_cells)}"
    p_repeats = getattr(row, P_UNPAIRED, getattr(row, "p_paired", np.nan))
    if np.isfinite(p_repeats):
        tip += f"; p, repeats {p_value(p_repeats)}"
    return shown + mark, tip


def _switched(
    static: str,
    said: list[list[tuple[float, str, str]]],
    features: list[Any],
    columns: list[Any],
    order: tuple[Clusters, list[int | None], str],
    names: Sequence[str] = ("Best first", "Clustered"),
    transposed: bool = False,
) -> str:
    """The heatmap that the page's script draws from its squares (``said``), with the switch of
    its ``order`` (the clustered one, the conditions' own, and the control's name), named by
    ``names``; ``static`` stays without the script. ``transposed``: the conditions are the rows."""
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
    if transposed:
        data |= {k: [*map(list, zip(*data[k], strict=True))] for k in ("d", "text", "hover")}
        swapped = (
            ("features", "conditions"),
            ("rows", "cols"),
            ("tree", "above"),
            ("cuts", "across"),
        )
        data |= {"down": best, "best": list(range(len(features))), "across": []}
        data |= {a: data[b] for pair in swapped for a, b in (pair, pair[::-1])}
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
    texts: dict[str, str] = TEXT.heatmap,
) -> str:
    """The heatmap's legend: which test each value and mark comes from (owner, 2026-10-02).
    ``against``: the control; ``counted``: how the {many} count and the warning of very small
    repeats; ``paired``: ``3 repeats``, whether the design is declared unpaired,
    so ✓ reads Welch's t-test, and when ✓ stands without the screen (too few values); ``drawn``:
    the marks drawn, the only ones explained, and how the features are ranked; ``more``: the
    sections after it; ``texts``: those of what the squares show."""
    marks, order = drawn
    repeats, unpaired, few = paired
    test = "Welch's t-test (unpaired design)" if unpaired else "the paired t-test"
    said = DIFFERS if unpaired else "reproducible"
    blue, red = (f'<span class="hm-key" style="background:{c}"></span>' for c in _POLES)
    places = {"cap": f"{D_CAP:g}", "full": f"{FULL_FOLD:g}", "low": f"{1 / FULL_FOLD:g}"}
    colours = texts["colours"].format(against=against, **places)
    lines = [legend_line(blue + red, colours)]
    if against != "its control":
        grey = f'<span class="hm-key" style="background:{GREY}"></span>'
        lines.append(legend_line(grey, TEXT.heatmap["grey"].format(against=against)))
    passed = texts["✓"].format(test=test, repeats=repeats, alone=few)
    explained = {
        "●": TEXT.heatmap["●"],
        "✓": f"<strong>{capital(said)}:</strong> {passed}",
        "–": "Not tested." if not few else texts["few"],
    }
    lines += [legend_line(mark, explained[mark]) for mark in marks]
    how, warning = counted
    first = f"<p>{texts['squares'].format(against=against, how=how)}</p>"
    first += f"<p>⚠️ {warning}</p>" if warning else ""
    # Said in sight, as the legend is closed at first (owner, 2026-12-29).
    named = {"●": "● candidate (exploratory)", "✓": f"✓ {said}", "–": "– not tested"}
    seen = " · ".join([texts["number"], *(named[mark] for mark in marks)])
    box = legend_box((TEXT.heatmap["question"], first + "".join(lines)), *more, more=order)
    return f'<p class="note">{seen}</p>{box}'


_POLES = tuple(f"rgb{pole}" for pole in (LOWER, HIGHER))
