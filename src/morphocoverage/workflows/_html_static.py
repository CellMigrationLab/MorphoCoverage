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
from ..embedding import Embedding
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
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


def legend_text(*markup: str | None) -> str:
    """The text for a figure legend (one for each figure), folded; empty without one."""
    said = "".join(f'<p class="legend-box">{text}</p>' for text in markup if text)
    return f"<details><summary>{FOR_LEGEND}</summary>{said}</details>" if said else ""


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


def printed(figures: Mapping[str, tuple[Any, str]], folder: Path, *text: str) -> str:
    """Under a figure of the page: its ``text`` for a figure legend (one for each
    figure), and its static ``figures`` (by file name, each with what it shows), saved in
    ``folder``."""
    taken, uris, tools = names_in(folder, ".png"), [], []
    for stem, (figure, label) in figures.items():
        name = unique_name(stem, taken)
        save(figure, folder, name)
        uris.append((figure_uri(name), label))
        links = f"{download(f'figures/{name}.pdf', 'PDF')} {download(f'figures/{name}.png', 'PNG')}"
        tools.append(f"{html.escape(label)}: {links}" if len(figures) > 1 else links)
    buttons = f'<p class="tools">{" · ".join(tools)}</p>'
    return legend_text(*map(html.escape, text)) + static_figure(uris, buttons)


def neighbours_text(words: Words, view: str, space: str, repeats: int) -> str:
    """Of the closest neighbours of each condition."""
    bar = OVERALL["bar" if repeats > 1 else "bar, one"]
    return words(
        OVERALL["neighbours"],
        space="" if space == ONE_SPACE else f"{space}, ",
        view=view,
        field=", never in the same field" if words.fields else "",
        bar=bar.format(repeats=count(repeats, "biological repeat")),
    )


def map_text(words: Words, values: str, embedding: Embedding, space: str, drawn: str) -> str:
    """Of one map: how many observations it holds and how it was made, from ``space`` (its
    features, in words); ``drawn``: what the arrows of a PCA are, empty for a UMAP."""
    points, settings = embedding.points, embedding.settings
    x = "pc1" if drawn else "umap1"
    points = points[points[x].notna()]
    held = ""
    if CONDITION_COLUMN in points and points[CONDITION_COLUMN].nunique() > 1:
        sizes = points[CONDITION_COLUMN].value_counts(sort=False)
        held = listing([f"{name} {n:,}" for name, n in sizes.items()], _NAMED)
        if REPEAT_COLUMN in points:
            held += f"; {count(points[REPEAT_COLUMN].nunique(), 'biological repeat')}"
        held = f" ({held})"
    if drawn:
        first, second = map(percent, embedding.explained)
        axes = OVERALL["pca"].format(first=first, second=second, drawn=drawn)
    else:
        neighbors, distance = settings["n_neighbors"], f"{settings['min_dist']:g}"
        axes = OVERALL["umap"].format(neighbors=neighbors, distance=distance)
    said = {"method": "PCA" if drawn else "UMAP", "n": f"{len(points):,}", "held": held}
    return words(OVERALL["map"], space=space, values=values, axes=axes, **said)


def similarity_text(words: Words, control: bool, tested: bool, repeats: int) -> str:
    """Of the three figures on how similar the conditions are.
    ``control``: they are on its scale; ``tested``: enough repeats for the last one."""
    return words(
        OVERALL["similar"],
        repeats=count(repeats, "biological repeat"),
        scale="of the control of the same repeat" if control else "within the conditions",
        mixed="fields" if words.fields else words("{many}"),
        across=OVERALL["similar, tested" if tested else "similar, not tested"],
    )


def heatmap_text(
    many: str, against: str, divided: str, repeats: int, test: str, clustered: str
) -> str:
    """Of every feature against the control, its values ``divided`` by it (where its mean is
    taken; empty: not divided); ``clustered``: how (``clustering_words``)."""
    across = CONDITIONS["not tested" if repeats < MIN_REPEATS else "tested"]
    said = CONDITIONS["heatmap"].format(
        against=against,
        cap=f"{D_CAP:g}",
        many=many,
        divided=CONDITIONS["divided"].format(against=against, where=divided) if divided else "",
        across=across.format(test=test, repeats=count(repeats, "biological repeat")),
    )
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
    "map_text",
    "moves_text",
    "neighbours_text",
    "printed",
    "save",
    "similarity_text",
    "static_figure",
]
