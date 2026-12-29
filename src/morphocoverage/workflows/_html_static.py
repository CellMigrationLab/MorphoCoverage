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

from .._wording import count, listing
from ..plots_pairwise import D_CAP
from ..sampling_unit._text_bank import section
from ..sampling_unit.contrast_repeats import MIN_REPEATS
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
OVERALL, CONDITIONS = section("overall").legends, section("conditions").legends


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
    return words(
        OVERALL["neighbours"],
        space="" if space == ONE_SPACE else f"{space}, ",
        view=view,
        field=", never in the same field" if words.fields else "",
        repeats=count(repeats, "repeat"),
        bar="the median of the repeats; point: one repeat" if repeats > 1 else "the share",
    )


def maps_text(words: Words, captions: Sequence[str], conditions: Mapping[str, int]) -> str:
    """Of the maps: how each was made (``captions``), then how many observations it holds."""
    held = listing([f"{name} {n:,}" for name, n in conditions.items()], _NAMED)
    held = f": {held}" if len(conditions) > 1 else ""
    said = " ".join(line if line.endswith(".") else f"{line}." for line in captions)
    return f"{said} {words(OVERALL['maps'], n=f'{sum(conditions.values()):,}', held=held)}"


def similarity_text(words: Words, control: bool, tested: bool) -> str:
    """Of the three figures on how similar the conditions are.
    ``control``: they are on its scale; ``tested``: enough repeats for the last one."""
    return words(
        OVERALL["similar"],
        scale="of the control of the same repeat" if control else "within the conditions",
        mixed="fields" if words.fields else words("{many}"),
        across=OVERALL["similar, tested" if tested else "similar, not tested"],
    )


def heatmap_text(many: str, against: str, repeats: int, test: str, clustered: str) -> str:
    """Of every feature against the control; ``clustered``: how (``clustering_words``)."""
    across = CONDITIONS["not tested" if repeats < MIN_REPEATS else "tested"]
    across = across.format(test=test, repeats=count(repeats, "repeat"))
    said = CONDITIONS["heatmap"].format(against=against, cap=f"{D_CAP:g}", many=many, across=across)
    return f"{said} Clustered: {clustered}" if clustered else said


def clustering_words(conditions: bool) -> str:
    """The type of clustering behind the clustered order, and its distances (``conditions``: they
    are clustered too)."""
    kinds = ("clustered", "clustered conditions")[: 1 + conditions]
    return " ".join(CONDITIONS[kind] for kind in kinds)


def moves_text(words: Words, have: str) -> str:
    """Of how much each result moves with the number of fields."""
    return words(section("plan").legends["moves"], have=have)


__all__ = [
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
