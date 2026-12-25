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

from .._palette import condition_palette
from .._parallel import at_once
from ..metadata import CONDITION_COLUMN, sorted_labels
from ..plots_pairwise import (
    PAIRED_NOTE,
    PANEL_KEYS,
    PANEL_TITLES,
    pair_notes,
    panel_letters,
)
from ._contrasts import normalisation_problem
from ._file_names import unique_name
from ._html_data import data_buttons, download, feature_data
from ._html_plotly import caption_lines, feature_specs, interactive_caption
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
    # The table across repeats the figures take the adjusted p from: every feature's, or the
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
    once, notes_above = _said_once(figures_by_view)
    blocks, names = [once] if once else [], {}
    explained: list[str] = []  # the randomization panel's notes the figures above give
    switch = _switch(views)
    taken: set[str] = set()
    saved = []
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
            notes = pair_notes(pairs, setup.own_references is not None) if paired else []
            legend = _legend(figure, paired, explained, notes)
            explained += notes
            box = _legend_box(legends.get(feature), index, len(parts))
            drawn_in = {key: figures_by_view[key][feature][index - 1] for key, _ in views}
            beside = _result_beside(discovery, drawn_in, views, notes_above)
            panels = _pair_row(feature, drawn_in, views) if paired else ""
            blocks.append(
                _feature_block(name, label, switch, (panels, beside), legend, box, uri, data)
            )
    control = (setup.figure_control or {}).get(CONDITION_COLUMN)
    colours = condition_colours(objects, fovs, control, highlighted(result.discovery)[0])
    specs = _specs(figures_by_view, prepared, checked_fovs, views, colours, names)
    for wait in saved:  # each figure on disk, or what went wrong raised
        wait()
    return blocks, specs


def _role(feature: str, top: list[str], readout: Any, index: int, parts: int) -> str:
    """What a figure shows: the feature's rank, the readout, or a declared feature, and its
    part of a split figure."""
    rank = f"best-ranked feature {top.index(feature) + 1}" if feature in top else ""
    role = rank or "a declared feature"
    if feature == readout:
        role = f"{rank}, the readout" if rank else "the readout"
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


def _legend(figure: Any, paired: bool, explained: list[str], notes: list[str]) -> str:
    """A figure's legend: panel A's caption, and panels B and C's when it has them, which
    read the same in every figure: explained under the first, and a note of panel C
    (``notes``) under the first figure that needs it (``explained``: the notes given above)."""
    caption = f'<span class="caption">{html.escape(interactive_caption(figure))}</span>'
    if not paired:
        return f"<p>{caption}</p>"
    new = html.escape(" ".join(note for note in notes if note not in explained))
    if explained:
        panels = "<p>(B) and (C): as in the first figure above.</p>"
        panels += f"<p>Also in (C): {new}</p>" if new else ""
    else:
        panels = f"<p>(B) {html.escape(PAIRED_NOTE)}</p><p>(C) {new}</p>"
    return f"<p>(A) {caption}</p>{panels}"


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


def _pair_row(feature: str, figures: dict[str, Any], views: list[tuple[str, Any]]) -> str:
    """The pairwise panels B and C under a figure, each saying what its statistics use in the
    view shown (``figures``: the feature's static figure of each view, for its pairs)."""
    words = {key: panel_words(view, feature, figures[key].pairwise) for key, view in views}

    letters = panel_letters()

    def said(panel: str) -> str:
        return "".join(
            f'<span class="panel-key" {_of_view(views, key)}><strong>'
            f"{html.escape(own[panel][:1].upper() + own[panel][1:])}</strong></span>"
            for key, own in words.items()
            if own[panel]
        )

    return (
        '<div class="pair-row">'
        + "".join(
            f'<div class="panel"><p class="panel-title"><b>{letters[panel]}</b> {title}'
            f'<span class="panel-key">{html.escape(PANEL_KEYS[panel])}</span>{said(panel)}</p>'
            f'<div class="pl-pair" data-panel="{panel}"></div></div>'
            for panel, title in PANEL_TITLES.items()
        )
        + "</div>"
    )


def _result_beside(
    discovery: Any, figures: dict[str, Any], views: list[tuple[str, Any]], above: list[str]
) -> str:
    """Under the raw view, the report's own result for the feature (``figure.report_result``,
    ``_report_beside``) without the sentences said ``above`` every figure; empty when the page
    draws no raw values or the report compared nothing."""
    setup = dict(views).get("raw")
    if setup is None:
        return ""
    pointer = report_pointer(setup, discovery)
    markup = result_markup(getattr(figures["raw"], "report_result", None), above)
    markup = markup or (f'<p class="note">{pointer}</p>' if pointer else "")
    return f'<div class="beside" {_of_view(views, "raw")}>{markup}</div>' if markup else ""


def _in_every(texts: list[list[str]]) -> list[str]:
    """The sentences that stand in every one of several ``texts``, in the first one's order."""
    if len(texts) < 2:
        return []
    return [line for line in texts[0] if all(line in text for text in texts[1:])]


def _said_once(figures_by_view: dict[str, Any]) -> tuple[str, list[str]]:
    """What stands under every figure of the page, said once above them (owner, 25 December
    2026): the sentences of their captions (``figure.said_above``, left out below), in every
    view, and those under the report's results, returned too. A sentence that one figure lacks
    stays under the others: it does not hold for all of them. The text to paste as a figure
    legend and the static figures stay whole, as each is used alone."""
    drawn = [[f for parts in view.values() for f in parts] for view in figures_by_view.values()]
    if len(drawn[0]) < 2:
        return "", []
    every = [figure for figures in drawn for figure in figures]
    captions = _in_every([caption_lines(figure)[1:] for figure in every])
    for figure in every:
        figure.said_above = captions
    results = [getattr(figure, "report_result", None) for figure in every]
    notes = _in_every([result.notes for result in results if result is not None])
    lines = " ".join(f"{line[:1].upper()}{line[1:]}." for line in captions)
    said = [("In every figure below:", lines)] if captions else []
    if notes:
        said.append(("Under every “The report's result for this feature” below:", " ".join(notes)))
    rows = "".join(
        f"<p><strong>{html.escape(where)}</strong> {html.escape(text)}</p>" for where, text in said
    )
    return (f'<div class="figure-legend">{rows}</div>' if rows else ""), notes


def _feature_block(
    name: str,
    label: str,
    switch: str,
    under: tuple[str, str],
    legend: str,
    box: str | None,
    uri: str,
    data: Any,
) -> str:
    """One figure's block: its interactive panels, what is ``under`` them (the pairwise panels
    and the report's result beside a raw plot, each empty without), its legend (and the text
    for a figure legend, ``box``, folded), its downloads and its static figure folded."""
    letter_a = '<p class="panel-title"><b>A</b></p>' if under[0] else ""
    return (
        f'<div class="feature" data-spec="{html.escape(name)}">'
        f'<div class="feature-head"><h4>{html.escape(label)}</h4><span class="tools">'
        f'{switch}<button type="button" class="dl full">Enlarge</button></span></div>'
        f'<div class="panel">{letter_a}'
        f'<div class="pl-plot" id="pl-{html.escape(name)}"></div></div>{"".join(under)}'
        f'<div class="figure-legend"><p><strong>Legend:</strong></p>{legend}</div>'
        + (
            "<details><summary>For a figure legend</summary>"
            f'<p class="legend-box">{box}</p></details>'
            if box is not None
            else ""
        )
        + f'<p class="note sampled"></p><p class="tools">'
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
