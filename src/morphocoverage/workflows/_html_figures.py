"""The HTML report's figures (private; html_report, _html_maps): each saved as PNG and PDF
and embedded (``save``); the maps are in ``_html_maps``.

- feature_figures: the discovery's best-ranked features, the readout when none ranks
  (plots), each with the CSV of what it draws (``_html_data``).
- figure_block: a figure with its download buttons (``_html_data.download``).
"""

from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from .._gels import APART_COLUMN, APART_MARK, APART_WHY
from .._palette import condition_palette
from .._parallel import at_once
from .._too_few import TOO_FEW
from .._unequal_words import HOW_COUNTED, unequal_words
from .._wording import listing
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, sorted_labels
from ..plots_pairwise import (
    CELL_PANEL,
    D_CAP,
    NO_SPREAD,
    PAIRED_PANEL,
    PANEL_TESTS,
    PANEL_TITLES,
    SIZE_PANEL,
    UNRESOLVED,
    UNRESOLVED_MARK,
    panel_letters,
    unpaired_words,
)
from ..sampling_unit._text_bank import section
from ..sampling_unit.legend_text import Drawn, plain_legend
from ._before_compare import size_note
from ._contrasts import normalisation_problem
from ._file_names import unique_name
from ._html_data import feature_data
from ._html_plotly import caption_lines, feature_specs, one_column, one_value
from ._html_render import legend_box, legend_line
from ._html_static import buttons, legend_text, save
from ._pairing import figure_inputs
from ._rare_share import share_column, with_share
from ._report_beside import panel_words, result_markup
from .answers import conditions
from .answers.words import capital
from .figures import highlighted, plots
from .retrospective import Report

SAID, MARKS = conditions.TEXT.figures, conditions.TEXT.marks

# The interactive figures use the static figures' palette (``_palette.condition_palette``,
# the control included); past its 12 colours the control and the hits keep theirs and the
# others are grey, and the legend and hover name each point.


def condition_colours(
    objects: pd.DataFrame, fovs: pd.DataFrame, control: Any, highlight: Any = ()
) -> dict:
    """Every condition's colour, by its place among all of them (the control first), the
    same in every interactive figure; past 12, the ``highlight`` ones in colour, the rest grey
    (a split feature figure colours its own, ``plots.plots_of_data``)."""
    values = [
        v for table in (fovs, objects) if CONDITION_COLUMN in table for v in table[CONDITION_COLUMN]
    ]
    names = sorted_labels([v for v in values if pd.notna(v)], control)
    return condition_palette(names, control, highlight)


def file_stem(name: Any, taken: set[str]) -> str:
    """``name`` as a file name and page id (letters, digits, ``-_.``), made unique among
    ``taken`` (``_file_names.unique_name``: ``a b`` and ``a_b`` are two features, two files)."""
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name)) or "feature"
    return unique_name(stem, taken)


def feature_figures(
    result: Report,
    objects: pd.DataFrame,
    fovs: pd.DataFrame,
    folder: Path,
    legends: Callable[[dict[str, Any]], dict[str, str]] | None = None,
    start: Callable[..., Any] = at_once,
) -> tuple[list[str], list[dict[str, Any]]]:
    """The best-ranked features: each figure's block (interactive, with its static PNG and
    PDF and its data as CSV, and the feature's text for a figure legend folded, which
    ``legends`` gives by feature from the figures) and the specs the page's script draws
    (``_html_plotly``). ``start`` saves the figures (``_parallel.work_beside``): in worker
    processes, or here."""
    setup = result.setup
    if setup.embedding_only:  # no feature to plot one at a time (owner, 2026-10-06)
        return [], []
    discovery = result.discovery
    drawn = plots(objects, fovs, setup, ranking=discovery)
    said_of = {str(f): html.escape(text) for f, text in (legends(drawn) if legends else {}).items()}
    # The views read the tables paired by repeat group, as ``plots`` does (#617).
    paired = figure_inputs(objects, fovs, setup)
    checked, checked_fovs, setup = paired.objects, paired.fovs, paired.setup
    views = _views(setup, checked, checked_fovs)
    figures_by_view = {views[0][0]: drawn}
    for key, view in views[1:]:
        figures_by_view[key] = plots(
            objects, fovs, view, features=list(drawn), pairwise=drawn, ranking=discovery
        )
    top = discovery.top(len(discovery.ranking)) if discovery is not None else []
    prepared = {key: with_share(view.prepared(checked, checked_fovs), view) for key, view in views}
    blocks: list[str] = []
    switch = _switch(views)
    names, taken, saved = {}, set(), []
    for feature, parts in drawn.items():
        stem = file_stem(feature, taken)
        # The data each figure draws, to draw it again outside (owner, 2026-10-02).
        data = feature_data(
            stem,
            feature,
            prepared,
            {key: figures_by_view[key][feature] for key in prepared if key in figures_by_view},
            checked_fovs,
            dict(views),
            folder,
        )
        for index, figure in enumerate(parts, start=1):
            name = file_stem(f"{stem}_{index}", taken) if len(parts) > 1 else stem
            names[f"{feature}#{index}"] = name
            role = _role(feature, top, setup, index, len(parts))
            saved.append(start(save, figure, folder, name))
            label = f"{feature}: {role}" if role else str(feature)
            pairs = getattr(figure, "pairwise", None)
            paired = pairs is not None and len(pairs) > 0
            said = said_of.get(str(feature)) or _plain_legend(feature, figure, setup)
            box = _legend_box(said, len(parts))
            drawn_in = {key: figures_by_view[key][feature][index - 1] for key, _ in views}
            units = setup.unit_word, setup.unit_words
            sizes = size_note(result.results.get("findings"), setup, feature)
            legend = sizes + _legend(drawn_in, views, str(feature), units, _paper(box))
            beside = result_markup(figure.report_result)
            panels = _pair_row(feature, figure, result.setup) if paired else ""
            repeats = _repeats_shown(figure)
            under = (panels, beside)
            blocks.append(_feature_block(name, label, switch, under, legend, data, repeats))
    control = (setup.figure_control or {}).get(CONDITION_COLUMN)
    colours = condition_colours(objects, fovs, control, highlighted(discovery)[0])
    specs = _specs(figures_by_view, prepared, checked_fovs, views, colours, names)
    for wait in saved:  # each figure on disk, or what went wrong raised
        wait()
    return blocks, specs


def _plain_legend(feature: Any, figure: Any, setup: Any) -> str | None:
    """The text for a figure legend where nothing is compared, from what the figure drew."""
    drawn = getattr(figure, "cluster_summaries", None)
    if drawn is None or drawn.empty:
        return None
    counts = drawn.rename(columns={REPEAT_COLUMN: "repeat"})[["condition", "repeat", "n"]]
    first = (setup.figure_control or {}).get(CONDITION_COLUMN)
    values = "normalised" if setup.normalize else "raw"
    kind = Drawn(setup.scale_of(feature), values=values, first=first)
    kind = kind.of_figures([figure])
    return html.escape(plain_legend(str(feature), counts, setup.unit_words, kind))


def _repeats_shown(figure: Any) -> str:
    """How a figure draws the repeats: in one ``column`` for each condition, ``apart``, or
    ``together`` (one repeat, or pooled)."""
    if one_column(figure):
        return "column"
    summaries = getattr(figure, "cluster_summaries", None)
    several = summaries is not None and summaries[REPEAT_COLUMN].nunique() > 1
    return "apart" if several else "together"


def _role(feature: str, top: list[str], setup: Any, index: int, parts: int) -> str:
    """What a figure shows: the feature's rank, the main feature, or a declared feature (nothing
    of the only one), and its part of a split figure."""
    part = f"part {index} of {parts}" if parts > 1 else ""
    if len(setup.columns) == 1:
        return part
    share = share_column(setup)
    if feature == share:  # not counted as a feature: no rank
        return part
    top = [f for f in top if f != share]
    rank = f"best-ranked feature {top.index(feature) + 1}" if feature in top else ""
    role = rank or "a declared feature"
    if feature == setup.readout:
        role = f"{rank}, the main feature" if rank else "the main feature"
    return f"{role}, {part}" if part else role


def _legend_box(legend: str | None, parts: int) -> str | None:
    """The feature's text for a figure legend, under each of its figures; of a figure in
    several ``parts``, whose n is of every part, saying so (#556)."""
    if legend is None:
        return None
    if parts == 1:
        return legend
    return SAID["parts"].format(parts=parts, legend=legend)


def _paper(legend: str | None) -> str:
    """The text for a figure legend, and beside it that its gap is to be filled in."""
    gap = section("feature_legend").drawn["blot"] in (legend or "")
    return legend_text(legend) + (f'<p class="note">{SAID["gap"]}</p>' if gap else "")


# The symbol of each line of a plot's caption, by the word it opens with.
_SYMBOLS = (("thick line", "━"), ("thin line", "│"), ("the thick", "━"), ("bar", "▮"))


def _caption_lines(figure: Any) -> str:
    """The plot's own caption as lines of the legend, each with its symbol."""
    out = []
    for line in caption_lines(figure)[1:]:
        low = line.lower()
        symbol = next((mark for word, mark in _SYMBOLS if word in low[:14]), "")
        symbol = symbol or ("●" if " a point" in low else "")
        out.append(legend_line(symbol, f"{html.escape(line[:1].upper() + line[1:])}."))
    return "".join(out)


_PANEL_LINES = {
    SIZE_PANEL: legend_line("🟥", SAID["higher"])
    + legend_line("🟦", SAID["lower"].format(cap=f"{D_CAP:g}")),
    CELL_PANEL: legend_line("🟩", SAID["p"]),
    PAIRED_PANEL: legend_line("🟩", SAID["p"]),
}


def _legend(
    figures: dict[str, Any],
    views: list[tuple[str, Any]],
    feature: str,
    units: tuple[str, str],
    paper: str,
) -> str:
    """A figure's legend: the plot's caption (``figures``: the figure of each view) and,
    with several conditions, what the squares of
    the panels under it show (``units``: the words for an observation and for several); at its
    end the text for a ``paper``."""
    one, many = units
    figure = figures[views[0][0]]
    title = SAID["question"]
    few = one_column(figure)
    plot = "".join(
        f"<div {_of_view(views, key)}>{legend_line('', html.escape(caption_lines(own)[0]))}</div>"
        for key, own in figures.items()
        if caption_lines(own)
    )
    if few:  # drawn otherwise than the static figure, whose caption the lines above are
        dot = SAID["● one value" if one_value(figure) else "●"].format(one=html.escape(one))
        plot = legend_line("●", dot) + legend_line("━", SAID["━"])
    else:
        plot += _caption_lines(figure)
    plot += legend_line("", SAID["raw"])
    plot += '<p class="note sampled"></p>'
    pairs = getattr(figure, "pairwise", None)
    if pairs is None or not len(pairs):
        return legend_box((title, plot), more=paper)
    letters = panel_letters(pairs)
    lines = {panel: _PANEL_LINES[panel] for panel in letters}
    for panel in lines:
        for mark, meaning in _panel_marks(pairs, panel):
            lines[panel] += legend_line(html.escape(mark), html.escape(f"{meaning}."))
    how = f" {HOW_COUNTED.format(many=many, control='the column')}" if CELL_PANEL in letters else ""
    squares = f"<p>{SAID['squares']}{how}</p>"
    alone = squares if len(letters) == 1 else ""  # one heatmap: under its own title
    whole = {
        SIZE_PANEL: "Cohen's d",
        CELL_PANEL: "p of the randomization test",
        PAIRED_PANEL: "p, each repeat counts once",
    }
    return legend_box(
        (f"A {title} {html.escape(feature)}", plot),
        *([(listing(list(letters.values()), 3), squares)] if len(letters) > 1 else []),
        *(
            (f"{letters[p]} {_panel_question(p, one)} ({html.escape(whole[p])})", alone + lines[p])
            for p in letters
        ),
        more=paper,
    )


def _panel_question(panel: str, one: str) -> str:
    """The question of a panel, of the page's observations."""
    units = f"measured {one} values" if one.endswith("value") else f"{one} values"
    return html.escape(PANEL_TITLES[panel].replace("measured values", units))


def _switch(views: list[tuple[str, Any]]) -> str:
    """The buttons switching a figure between its values (raw, normalised), when it has
    several."""
    switch = "".join(
        f'<button type="button" data-key="values" data-value="{key}" '
        f'aria-pressed="{str(key == views[0][0]).lower()}">{key.capitalize()}</button>'
        for key, _ in views
    )
    return (
        f'<span class="seg" role="group" aria-label="Values">{switch}</span>'
        if len(views) > 1
        else ""
    )


def _of_view(views: list[tuple[str, Any]], key: str) -> str:
    """The attributes of what belongs to one of the ``views``: shown with it by the page's
    script, hidden at first unless it is the first."""
    return f'data-view="{key}"' + ("" if key == views[0][0] else " hidden")


def _panel_title(letter: str, question: str, said: str) -> str:
    """A panel's title: its letter, its question and what answers it (the paragraph is left
    open for what this panel uses)."""
    return (
        f'<p class="panel-title"><b>{letter}</b> <span class="pq">{html.escape(question)}</span>'
        f'<span class="ptest">{html.escape(said)}</span>'
    )


def _pair_row(feature: str, figure: Any, setup: Any) -> str:
    """The pairwise panels under a figure, each saying what its statistics use, and the warning of
    the repeats with very few observations."""
    pairs = figure.pairwise
    words = panel_words(setup, feature, pairs)
    panels = "".join(
        f'<div class="panel">{_panel_title(letter, PANEL_TITLES[panel], PANEL_TESTS[panel])}'
        f'<span class="panel-key"><strong>{html.escape(capital(words[panel]))}</strong></span></p>'
        f'<div class="pl-pair" data-panel="{panel}"></div></div>'
        for panel, letter in panel_letters(pairs).items()
    )
    said = unequal_words(pairs["few_repeats"], setup.unit_words)
    note = f'<p class="note">⚠️ {html.escape(said)}</p>' if said else ""
    return f'<div class="pair-row">{panels}</div>{note}'


def _feature_block(
    name: str,
    label: str,
    switch: str,
    under: tuple[str, str],
    legend: str,
    data: Any,
    repeats: str,
) -> str:
    """One figure's block: its interactive panels, what is ``under`` them (the pairwise panels
    and the report's result, in Details, each empty without), its legend and its downloads."""
    letter = "A" if under[0] else ""
    title_a = _panel_title(letter, SAID["question"], SAID[repeats]) + "</p>"
    return (
        f'<div class="feature" data-spec="{html.escape(name)}">'
        f'<div class="feature-head"><h4>{html.escape(label)}</h4><span class="tools">'
        f'{switch}<button type="button" class="dl full">Enlarge</button></span></div>'
        f'<div class="panel">{title_a}'
        f'<div class="pl-plot" id="pl-{html.escape(name)}"></div></div>{under[0]}{legend}'
        f"{buttons([(name, label)], data)}"
        + (f"<details><summary>Details</summary>{under[1]}</details>" if under[1] else "")
        + "</div>"
    )


def _specs(
    figures_by_view: dict[str, Any],
    prepared: dict[str, Any],
    fovs: pd.DataFrame,
    views: list[tuple[str, Any]],
    colours: dict,
    names: dict[str, str],
) -> list[dict[str, Any]]:
    """The specs the page's script draws, one per figure, with its data in every view."""
    by_view = {}
    for key, view in views:
        by_view[key] = feature_specs(
            figures_by_view[key], prepared[key], fovs, view, colours, names
        )
    first = views[0][0]
    return [
        {
            "id": spec["id"],
            "feature": spec["feature"],
            "current": first,
            "views": {key: by_view[key][i] for key in by_view},
        }
        for i, spec in enumerate(by_view[first])
    ]


def _views(setup: Any, objects: pd.DataFrame, fovs: pd.DataFrame) -> list[tuple[str, Any]]:
    """The values the feature figures can show: those the setup declares first, and, when a
    control condition is declared, the others (raw or normalised to each repeat's control,
    unless ``normalisation_problem`` says why not: ``objects`` and ``fovs`` are checked, as
    ``plots`` prepares them)."""
    declared = "normalised" if setup.normalize is not None else "raw"
    views = [(declared, setup)]
    if CONDITION_COLUMN not in (setup.figure_control or {}):
        return views
    if declared == "raw" and _unnormalisable(setup, objects, fovs) is not None:
        return views  # the declared values only
    other = replace(setup, normalize=None if setup.normalize else "control_mean")
    return [*views, ("raw" if declared == "normalised" else "normalised", other)]


def _unnormalisable(setup: Any, objects: pd.DataFrame, fovs: pd.DataFrame) -> str | None:
    """Why ``setup.prepared`` cannot normalise these checked tables to the control (a repeat
    without control objects, a control mean zero, negative or undefined), or ``None``; any
    other error raises."""
    return normalisation_problem(setup, objects, fovs)


def _panel_marks(table: pd.DataFrame, panel: str) -> list[tuple[str, str]]:
    """The marks the squares of ``panel`` hold in place of a number for the pairs of ``table``,
    each with what it means: only those the panel shows."""
    held, marks = set(table["status"]), []
    if panel != PAIRED_PANEL:
        size = panel == SIZE_PANEL
        if (table["shared_repeats"].eq(0) & table["d"].notna()).any():
            marks.append(("†", MARKS["unshared, d"]) if size else ("–", MARKS["unshared"]))
        if UNRESOLVED in held and not size:
            marks.append((UNRESOLVED_MARK, MARKS["unresolved"]))
        if TOO_FEW in held:
            marks.append(("–", MARKS["too few"]))
        elif NO_SPREAD in held and not size:
            marks.append(("–", MARKS["one value"]))
        return marks
    known: set[str] = set()
    for pair in table[table["p_paired"].isna()].itertuples():
        mark, _ = unpaired_words(pair)
        if mark not in known:
            known.add(mark)
            marks.append((mark, MARKS["few repeats" if mark == "–" else "same difference"]))
    return [*marks, (APART_MARK, APART_WHY)] if APART_COLUMN in table else marks
