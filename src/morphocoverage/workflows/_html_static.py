"""What each figure of the page has under it, the same everywhere (private; ``html_report``): its
text for a figure legend and its static figure, as in the PDF, both folded.

The texts say what is drawn and how it is calculated, with the numbers of the data; none says
what a result means.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .._wording import count, listing, percent
from ..plots_pairwise import D_CAP
from ..sampling_unit import result_rules as rules
from ..sampling_unit._condition_similarity import ALIKE, TRUSTED
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..separation import K
from ._feature_space import ONE_SPACE
from ._file_names import names_in, unique_name
from ._html_data import download
from .answers.words import Words

FOR_LEGEND, STATIC = "For a figure legend", "The static figure (as in the PDF)"
# Conditions named with their number in one text.
_NAMED = 12
# The widest a static PNG is drawn, in pixels: a split figure of 12 conditions is 27 inches
# wide, which at 150 dpi made PNGs of 4113 pixels; past this width the dpi is lowered.
PNG_PIXELS = 2400
CLUSTERING = "agglomerative hierarchical clustering, average linkage"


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


def legend_text(markup: str | None) -> str:
    """The text for a figure legend, folded; empty without one."""
    if not markup:
        return ""
    return f'<details><summary>{FOR_LEGEND}</summary><p class="legend-box">{markup}</p></details>'


def static_figure(uris: Sequence[tuple[str, str]], tools: str = "") -> str:
    """The static figures (each its path on the page and what it shows), folded, after their
    download buttons (``tools``)."""
    drawn = "".join(
        f'<figure><img src="{uri}" data-file="{uri}" alt="{html.escape(label)}" loading="lazy">'
        "</figure>"
        for uri, label in uris
    )
    drawn = f'<div class="figures">{drawn}</div>' if len(uris) > 1 else drawn
    return f"<details><summary>{STATIC}</summary>{tools}{drawn}</details>"


def printed(figures: Mapping[str, tuple[Any, str]], folder: Path, text: str) -> str:
    """Under a figure of the page: its ``text`` for a figure legend, and its static ``figures``
    (by file name, each with what it shows), saved in ``folder``."""
    taken, uris, tools = names_in(folder, ".png"), [], []
    for stem, (figure, label) in figures.items():
        name = unique_name(stem, taken)
        save(figure, folder, name)
        uris.append((figure_uri(name), label))
        links = f"{download(f'figures/{name}.pdf', 'PDF')} {download(f'figures/{name}.png', 'PNG')}"
        tools.append(f"{html.escape(label)}: {links}" if len(figures) > 1 else links)
    buttons = f'<p class="tools">{" · ".join(tools)}</p>'
    return legend_text(html.escape(text)) + static_figure(uris, buttons)


def neighbours_text(words: Words, view: str, space: str, repeats: int) -> str:
    """Of the closest neighbours of each condition."""
    over = "the median of the repeats; point: one repeat" if repeats > 1 else "the share"
    field = ", never in the same field" if words.fields else ""
    named = "" if space == ONE_SPACE else f"{space}, "
    return words(
        f"Share of the {K} closest neighbours of {{a}} {{one}} that come from its own condition "
        f"({named}{view} values), searched in the same biological repeat{field}. "
        f"{count(repeats, 'repeat')}. Bar: {over}; black line: the share that chance gives. "
        "A description, not a test."
    )


def maps_text(words: Words, captions: Sequence[str], conditions: Mapping[str, int]) -> str:
    """Of the maps: how each was made (``captions``), then how many observations it holds."""
    total = f"{sum(conditions.values()):,} {words('{many}')}"
    held = listing([f"{name} {n:,}" for name, n in conditions.items()], _NAMED)
    named = f": {held}" if len(conditions) > 1 else ""
    said = " ".join(line if line.endswith(".") else f"{line}." for line in captions)
    return f"{said} {words('One dot is one {one}')} ({total}{named}), coloured by condition."


def similarity_text(words: Words, control: bool, tested: bool) -> str:
    """Of the three figures on how similar the conditions are.
    ``control``: they are on its scale; ``tested``: enough repeats for the last one."""
    scale = "of the control of the same repeat" if control else "within the conditions"
    reproducible = (
        "p of a one-sided t-test on the repeats, that the distance is larger than chance"
        if tested
        else f"not tested, fewer than {MIN_REPEATS} repeats hold both conditions"
    )
    mixed = "fields" if words.fields else "{many}"
    return words(
        "A: distance between the mean {one} of two conditions over all the features, each feature "
        f"in SD {scale}, features that say nearly the same counted "
        f"once (rank correlation of about {ALIKE:g} or more), minus the distance that chance "
        f"gives; the mean of the repeats. Tree: {CLUSTERING} of these "
        f"distances; blue: the branch comes back in {percent(TRUSTED)} or more of the trees when "
        f"the {mixed} are drawn again. B: p of a randomization test, the {mixed} of both "
        "conditions mixed within each repeat (exploratory). C: "
        f"{reproducible}. Green: p ≤ 0.05. No p is corrected for "
        "the number of tests."
    )


def heatmap_text(many: str, against: str, repeats: int, test: str, clustered: str) -> str:
    """Of every feature against the control."""
    reproducible = f"✓: also p ≤ 0.05 in {test} on the means of {count(repeats, 'repeat')}."
    if repeats < MIN_REPEATS:
        reproducible = f"Across the repeats: not tested, fewer than {MIN_REPEATS}."
    text = (
        f"Cohen's d of each feature, each condition against {against}. Blue: lower; red: higher; "
        f"the colour is full from {D_CAP:g}. ●: p ≤ 0.05 in a randomization test on the {many} "
        f"(exploratory). {reproducible} No p is corrected for the number of tests."
    )
    if clustered:  # how (``clustering_words``)
        text += f" Clustered: {clustered}"
    return text


def clustering_words(conditions: bool) -> str:
    """The type of clustering behind the clustered order, and its distances (``conditions``: they
    are clustered too)."""
    text = (
        f"{CLUSTERING}. Distance between two features: 1 minus their Spearman rank correlation, "
        "whatever its sign."
    )
    if conditions:
        text += " Distance between two conditions: over all the features."
    return text


def moves_text(words: Words, have: str) -> str:
    """Of how much each result moves with the number of fields."""
    return words(
        "How much each difference from the control moves when other fields are drawn, against the "
        f"number of fields {{place}}. 100% is the most that a stable result may move: "
        f"{rules.STABLE_SD:g} SD, or {rules.SHARE_WORDS} of the difference when that is more. "
        "Thin line: one result; thick line: their median; dashed line: the fields imaged "
        f"({have}). Calculated from how much the fields imaged differ."
    )


__all__ = [
    "CLUSTERING",
    "clustering_words",
    "figure_uri",
    "heatmap_text",
    "legend_text",
    "maps_text",
    "moves_text",
    "neighbours_text",
    "printed",
    "save",
    "similarity_text",
    "static_figure",
]
