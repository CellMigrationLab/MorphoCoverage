"""The HTML report's figures (private; html_report, _html_maps): each saved as PNG and PDF
and embedded (``save``); the maps are in ``_html_maps``.

- feature_figures: the discovery's best-ranked features, the readout when none ranks
  (plots), each with the CSV of what it draws (``_html_data``).
- figure_block: a figure with its download buttons (``_html_data.download``).
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from .._palette import condition_palette
from .._parallel import at_once
from .._too_few import MIN_PER_REPEAT, MIN_VALUES, TOO_FEW
from .._wording import listing
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, sorted_labels
from ..plots_pairwise import (
    APART,
    APART_MARK,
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
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ._contrasts import normalisation_problem
from ._file_names import unique_name
from ._html_data import data_buttons, download, feature_data
from ._html_plotly import caption_lines, feature_specs, one_column
from ._html_render import legend_box, legend_line
from ._pairing import figure_inputs
from ._rare_share import with_share
from ._report_beside import panel_words, report_pointer, result_markup
from .figures import highlighted, plots
from .retrospective import Report

# The interactive figures use the static figures' palette (``_palette.condition_palette``,
# the control included); past its 12 colours the control and the hits keep theirs and the
# others are grey, and the legend and hover name each point.


# The widest a static PNG is drawn, in pixels: a split figure of 12 conditions is 27 inches
# wide, which at 150 dpi made PNGs of 4113 pixels; past this width the dpi is lowered.
PNG_PIXELS = 2400


def figure_uri(name: str) -> str:
    """The path of the figure ``name``'s PNG as the page refers to it."""
    return f"figures/{name}.png"


def save(figure: Any, folder: Path, name: str) -> str:
    """``name``.png and .pdf in ``folder``; the PNG's path as the page refers to it (given
    its data when the page carries it, ``_html_data.inline_images``)."""
    width = max(figure.get_size_inches())
    figure.savefig(folder / f"{name}.png", dpi=min(150, PNG_PIXELS / width))
    figure.savefig(folder / f"{name}.pdf")
    return figure_uri(name)


def figure_block(uri: str, name: str, caption: str) -> str:
    """A static figure with its caption and its PDF and PNG download links."""
    return (
        f'<figure><img src="{uri}" data-file="{uri}" alt="{html.escape(caption)}" '
        'loading="lazy">'
        f"<figcaption>{html.escape(caption)} · "
        f"{download(f'figures/{name}.pdf', 'PDF')} {download(f'figures/{name}.png', 'PNG')}"
        "</figcaption></figure>"
    )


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
    legends: dict[str, str] | None = None,
    start: Callable[..., Any] = at_once,
) -> tuple[list[str], list[dict[str, Any]]]:
    """The best-ranked features: each figure's block (interactive, with its static PNG and
    PDF and its data as CSV, and the feature's text for a figure legend folded, ``legends``
    as markup by feature) and the specs the page's script draws (``_html_plotly``). ``start``
    saves the figures (``_parallel.work_beside``): in worker processes, or here."""
    legends = legends or {}
    setup = result.setup
    if setup.embedding_only:  # no feature to plot one at a time (owner, 2026-10-06)
        return [], []
    # The table across repeats the figures take p from: every feature's, or the
    # readout's alone.
    table = result.discovery if result.discovery is not None else result.results.get("contrast")
    drawn = plots(objects, fovs, setup, ranking=table)
    # The views read the tables paired by repeat group, as ``plots`` does (#617).
    paired = figure_inputs(objects, fovs, setup)
    checked, checked_fovs, setup = paired.objects, paired.fovs, paired.setup
    views = _views(setup, checked, checked_fovs)
    figures_by_view = {views[0][0]: drawn}
    for key, view in views[1:]:
        figures_by_view[key] = plots(objects, fovs, view, features=list(drawn), ranking=table)
    discovery = result.discovery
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
            role = _role(feature, top, result.setup.readout, index, len(parts))
            uri = figure_uri(name)
            saved.append(start(save, figure, folder, name))
            label = f"{feature}: {role}"
            pairs = getattr(figure, "pairwise", None)
            paired = pairs is not None and len(pairs) > 0
            box = _legend_box(legends.get(feature), index, len(parts))
            drawn_in = {key: figures_by_view[key][feature][index - 1] for key, _ in views}
            legend = _legend(drawn_in, views, str(feature), box, setup.unit_word)
            beside = _result_beside(discovery, drawn_in, views)
            panels = _pair_row(feature, drawn_in, views) if paired else ""
            repeats = _repeats_shown(figure)
            under = (panels, beside)
            blocks.append(_feature_block(name, label, switch, under, legend, uri, data, repeats))
    control = (setup.figure_control or {}).get(CONDITION_COLUMN)
    colours = condition_colours(objects, fovs, control, highlighted(result.discovery)[0])
    specs = _specs(figures_by_view, prepared, checked_fovs, views, colours, names)
    for wait in saved:  # each figure on disk, or what went wrong raised
        wait()
    return blocks, specs


def _repeats_shown(figure: Any) -> str:
    """How a figure draws the repeats: in one ``column`` for each condition, ``apart``, or
    ``together`` (one repeat, or pooled)."""
    if one_column(figure):
        return "column"
    summaries = getattr(figure, "cluster_summaries", None)
    several = summaries is not None and summaries[REPEAT_COLUMN].nunique() > 1
    return "apart" if several else "together"


def _role(feature: str, top: list[str], readout: Any, index: int, parts: int) -> str:
    """What a figure shows: the feature's rank, the main feature, or a declared feature, and its
    part of a split figure."""
    rank = f"best-ranked feature {top.index(feature) + 1}" if feature in top else ""
    role = rank or "a declared feature"
    if feature == readout:
        role = f"{rank}, the main feature" if rank else "the main feature"
    if parts > 1:
        role += f", part {index} of {parts}"
    return role


def _legend_box(legend: str | None, index: int, parts: int) -> str | None:
    """The feature's text for a figure legend, under its first figure only; of a figure in
    several ``parts``, whose n is of every part, saying so (#556)."""
    if legend is None or index > 1:
        return None
    if parts == 1:
        return legend
    return f"{parts} figures, one legend: n and the tests are of all of them. {legend}"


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
    SIZE_PANEL: legend_line("🟥", "The row is higher than the column.")
    + legend_line("🟦", f"The row is lower. The colour is full from {D_CAP:g}."),
    CELL_PANEL: legend_line("🟩", "p of 0.05 or less, darker for a smaller p. Pale: above 0.05."),
    PAIRED_PANEL: legend_line("🟩", "p of 0.05 or less, darker for a smaller p. Pale: above 0.05."),
}


def _legend(
    figures: dict[str, Any],
    views: list[tuple[str, Any]],
    feature: str,
    box: str | None,
    one: str,
) -> str:
    """A figure's legend: the plot's caption (``figures``: the figure of each view) and,
    with several conditions, what the squares of
    the panels under it show (``box``: the feature's text for a figure legend, folded;
    ``one``: the word for an observation)."""
    figure = figures[views[0][0]]
    title = "What do the data look like?"
    few = one_column(figure)
    plot = "".join(
        f"<div {_of_view(views, key)}>{legend_line('', html.escape(caption_lines(own)[0]))}</div>"
        for key, own in figures.items()
        if caption_lines(own)
    )
    if few:  # drawn otherwise than the static figure, whose caption the lines above are
        plot = legend_line("●", f"One {html.escape(one)}. Hover for its repeat.") + legend_line(
            "━", "The median of all the repeats. The thin line: the middle half of the values."
        )
    else:
        plot += _caption_lines(figure)
    plot += legend_line("", "Raw values without a unit are in the unit of your table.")
    plot += '<p class="note sampled"></p>'
    pairs = getattr(figure, "pairwise", None)
    folded = (
        f'<details><summary>For a figure legend</summary><p class="legend-box">{box}</p></details>'
        if box is not None
        else ""
    )
    if pairs is None or not len(pairs):
        return legend_box((title, plot), more=folded)
    letters = _letters([pairs])
    lines = {panel: _PANEL_LINES[panel] for panel in letters}
    for panel in lines:
        for mark, meaning in _panel_marks(pairs, panel):
            lines[panel] += legend_line(html.escape(mark), html.escape(f"{meaning}."))
    squares = "<p>Each square compares its row with its column. Each pair is shown once.</p>"
    alone = squares if len(letters) == 1 else ""  # one heatmap: under its own title
    whole = {
        SIZE_PANEL: "Cohen's d",
        CELL_PANEL: f"p, every {one} together",
        PAIRED_PANEL: "p, each repeat counts once",
    }
    return legend_box(
        (f"A {title} {html.escape(feature)}", plot),
        *([(listing(list(letters.values()), 3), squares)] if len(letters) > 1 else []),
        *(
            (f"{letters[p]} {_panel_question(p, one)} ({html.escape(whole[p])})", alone + lines[p])
            for p in letters
        ),
        more=folded,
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


def _letters(pairs: Sequence[pd.DataFrame]) -> dict[str, str]:
    """The pairwise panels drawn and their letters: without those on every value when each of
    their squares is a dash (one value for each repeat)."""
    letters = panel_letters()
    if all(table["status"].eq(TOO_FEW).all() for table in pairs):
        letters = {PAIRED_PANEL: letters[SIZE_PANEL]}
    return letters


def _pair_row(feature: str, figures: dict[str, Any], views: list[tuple[str, Any]]) -> str:
    """The pairwise panels under a figure, each saying what its statistics use in the
    view shown (``figures``: the feature's static figure of each view, for its pairs)."""
    words = {key: panel_words(view, feature, figures[key].pairwise) for key, view in views}

    def said(panel: str) -> str:
        return "".join(
            f'<span class="panel-key" {_of_view(views, key)}><strong>'
            f"{html.escape(own[panel][:1].upper() + own[panel][1:])}</strong></span>"
            for key, own in words.items()
            if own[panel]
        )

    def drawn(panel: str) -> str:
        return f'{said(panel)}</p><div class="pl-pair" data-panel="{panel}"></div>'

    return (
        '<div class="pair-row">'
        + "".join(
            f'<div class="panel">{_panel_title(letter, PANEL_TITLES[panel], PANEL_TESTS[panel])}'
            f"{drawn(panel)}</div>"
            for panel, letter in _letters([own.pairwise for own in figures.values()]).items()
        )
        + "</div>"
    )


def _result_beside(discovery: Any, figures: dict[str, Any], views: list[tuple[str, Any]]) -> str:
    """Under the raw view, the report's own result for the feature (``figure.report_result``,
    ``_report_beside``); empty when the page draws no raw values or the report compared
    nothing."""
    setup = dict(views).get("raw")
    if setup is None:
        return ""
    pointer = report_pointer(setup, discovery)
    markup = result_markup(getattr(figures["raw"], "report_result", None))
    markup = markup or (f'<p class="note">{pointer}</p>' if pointer else "")
    return f'<div class="beside" {_of_view(views, "raw")}>{markup}</div>' if markup else ""


def _feature_block(
    name: str,
    label: str,
    switch: str,
    under: tuple[str, str],
    legend: str,
    uri: str,
    data: Any,
    repeats: str,
) -> str:
    """One figure's block: its interactive panels, what is ``under`` them (the pairwise panels
    and the report's result beside a raw plot, each empty without), its legend, its
    downloads and its static figure folded."""
    shown = {
        "together": "One dot is one value.",
        "apart": "One dot is one value. The repeats are side by side.",
        "column": "One dot is one value. In each column, the repeats are in the same order.",
    }[repeats]
    letter = "A" if under[0] else ""
    title_a = _panel_title(letter, "What do the data look like?", shown) + "</p>"
    return (
        f'<div class="feature" data-spec="{html.escape(name)}">'
        f'<div class="feature-head"><h4>{html.escape(label)}</h4><span class="tools">'
        f'{switch}<button type="button" class="dl full">Enlarge</button></span></div>'
        f'<div class="panel">{title_a}'
        f'<div class="pl-plot" id="pl-{html.escape(name)}"></div></div>{under[0]}{legend}'
        f'{under[1]}<p class="tools">'
        f"{download(f'figures/{name}.pdf', 'PDF')} {download(f'figures/{name}.png', 'PNG')}"
        f" {data_buttons(data)}"
        "</p><details><summary>The static figure (as in the PDF)</summary>"
        f'<figure><img src="{uri}" data-file="{uri}" alt="{html.escape(label)}" '
        'loading="lazy"></figure>'
        "</details></div>"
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
    held = set(table["status"])
    apart = (APART_MARK, "divided by different controls: compared only on the raw values")
    marks = [apart] if APART in held else []
    if panel != PAIRED_PANEL:
        size = panel == SIZE_PANEL
        if (table["shared_repeats"].eq(0) & table["d"].notna()).any():
            said = "imaged in different repeats"
            marks.append(
                ("†", f"{said}: d also holds the difference between the repeats")
                if size
                else ("–", f"no test: {said}")
            )
        if UNRESOLVED in held and not size:
            marks.append((UNRESOLVED_MARK, "no p: the values are too alike to order the shuffles"))
        if TOO_FEW in held:
            least = f"{MIN_PER_REPEAT} in a typical repeat and {MIN_VALUES} in total"
            marks.append(("–", f"too few values for d and its test ({least}, on both sides)"))
        elif NO_SPREAD in held and not size:
            marks.append(("–", "no test: one value everywhere"))
        return marks
    known = {mark for mark, _ in marks}
    for pair in table[table["p_paired"].isna()].itertuples():
        mark, _ = unpaired_words(pair)
        if mark not in known:
            known.add(mark)
            few = f"not tested: fewer than {MIN_REPEATS} repeats imaged both"
            same = "not tested: the difference is the same in every repeat"
            marks.append((mark, few if mark == "–" else same))
    return marks
