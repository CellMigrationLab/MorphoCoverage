"""What each figure of the page has with it, the same everywhere (private; ``html_report``): its
text for a figure legend, in the panel of its legend, and one row of buttons that save its static
figure (PDF and PNG) and its data.

The texts say what is drawn and how it is calculated, with the numbers of the data; none says
what a result means.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .._figure_layout import remove_legend
from .._palette import GREY
from .._wording import count, percent
from ..embedding import Embedding
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN
from ..plots_pairwise import D_CAP
from ..sampling_unit._text_bank import section
from ..separation import Separation
from ._feature_space import ONE_SPACE
from ._file_names import names_in, unique_name
from ._html_data import data_buttons, download
from ._html_render import PAPER
from .answers.words import Words

FOR_LEGEND = "For a figure legend"
# A PNG is drawn at the resolution of print, less past this many pixels (a wide split figure).
PNG_DPI, PNG_PIXELS = 300, 3000
OVERALL, CONDITIONS = section("overall").legends, section("conditions").legends


def save(figure: Any, folder: Path, name: str) -> None:
    """``name``.png and .pdf in ``folder``, without words under the figure: the page has them."""
    remove_legend(figure)
    # As large as what is drawn: no long name is cut, no empty margin is left.
    room = {"bbox_inches": "tight", "pad_inches": 0.08}
    if figure.get_layout_engine():
        figure.draw_without_rendering()  # its panels take their final places
    dpi = min(PNG_DPI, PNG_PIXELS / (max(figure.get_tightbbox().size) + 0.2))
    figure.savefig(folder / f"{name}.png", dpi=dpi, **room)
    figure.savefig(folder / f"{name}.pdf", **room)


def legend_text(*markup: str | None) -> str:
    """The text for a figure legend (one for each figure), the end of the figure's legend
    (``legend_box``); empty without one."""
    said = "".join(f"{PAPER}{text}</p>" for text in markup if text)
    return f'<p class="vh"><strong>{FOR_LEGEND}</strong></p>{said}' if said else ""


def buttons(figures: Sequence[tuple[str, str]], data: Sequence[tuple[str, str]] = ()) -> str:
    """The row under a figure: its static ``figures`` (file name and what it shows, said when
    there are several) as PDF and PNG, then its ``data`` (``data_buttons``)."""
    row = []
    for name, label in figures:
        links = f"{download(f'figures/{name}.pdf', 'PDF')} {download(f'figures/{name}.png', 'PNG')}"
        row.append(f"<span>{html.escape(label)}: {links}</span>" if len(figures) > 1 else links)
    return f'<p class="tools">{" ".join([*row, data_buttons(data)])}</p>'


def printed(
    figures: Mapping[str, tuple[Any, str]], folder: Path, data: Sequence[tuple[str, str]] = ()
) -> str:
    """The row under a figure of the page (``buttons``), its static ``figures`` (by file name,
    each with what it shows) saved in ``folder``."""
    taken, saved = names_in(folder, ".png"), []
    for stem, (figure, label) in figures.items():
        name = unique_name(stem, taken)
        save(figure, folder, name)
        saved.append((name, label))
    return buttons(saved, data)


def neighbours_text(
    words: Words, view: str, space: str, shown: str, repeats: Sequence[int], found: Separation
) -> str:
    """Of the closest neighbours of each condition, counted in ``found``; ``shown``: the features
    drawn, in words, ``space`` the first of them; ``repeats``: how many each condition has."""
    few, most = min(repeats), max(repeats)
    bar = OVERALL["bar" if most > 1 else "bar, one"]
    k = found.table[found.table["space"].eq(space) & found.table["score"].eq("condition")]["k"]
    apart = "apart, wells" if found.settings.get("wells") == "several" else "apart, fields"
    return words(
        OVERALL["neighbours"],
        space="" if space == ONE_SPACE else f"{shown}, ",
        centred=OVERALL["centred"] if space != ONE_SPACE and view == "normalised" else "",
        view=view,
        apart=OVERALL[apart] if words.fields else "",
        bar=words(
            bar,
            k=" to ".join(str(n) for n in sorted({k.min(), k.max()})),
            repeats=f"{few} to " * (few < most) + count(most, "biological repeat"),
        ),
    )


def map_text(
    words: Words, values: str, embedding: Embedding, space: str, drawn: str, figure: Any
) -> str:
    """Of one map: how many observations it holds and how it was made, from ``space`` (its
    features, in words); ``drawn``: what the arrows of a PCA are, empty for a UMAP; ``figure``:
    its static figure, for the order of the conditions and the observations out of its view."""
    points, settings = embedding.points, embedding.settings
    x = "pc1" if drawn else "umap1"
    points = points[points[x].notna()]
    held = sizes = ""
    drawn_from = len(embedding.points)
    sampled = ""
    if len(points) < drawn_from:
        least = f"{settings['least_of_each']:,}"
        sampled = OVERALL["sampled"].format(every=f"{drawn_from:,}", least=least)
    if CONDITION_COLUMN in points and points[CONDITION_COLUMN].nunique() > 1:
        counts = points[CONDITION_COLUMN].value_counts()
        counts = counts.reindex([c for c in figure.colours if c in counts.index])
        sizes = f" ({_sizes(counts, figure.colours)})"
        if REPEAT_COLUMN in points:
            held = f" from {count(points[REPEAT_COLUMN].nunique(), 'biological repeat')}"
    if drawn:
        first, second = map(percent, embedding.explained)
        axes = OVERALL["pca"].format(first=first, second=second, drawn=drawn)
    else:
        neighbors, distance = settings["n_neighbors"], f"{settings['min_dist']:g}"
        few = settings["directions"]
        read = OVERALL["directions"].format(n=few) if few else ""
        axes = OVERALL["umap"].format(directions=read, neighbors=neighbors, distance=distance)
    said = {
        "method": "Principal component analysis (PCA)" if drawn else "UMAP",
        "n": f"{len(points):,}",
        "sampled": sampled,
        "held": held,
        "sizes": sizes,
    }
    outside = count(figure.outside, words.one, words.many) if figure.outside else ""
    said["outside"] = OVERALL["outside"].format(n=outside) if outside else ""
    return words(OVERALL["map"], space=space, values=values, axes=axes, **said)


def _sizes(counts: Any, colours: Mapping[Any, str]) -> str:
    """``DMSO, n = 7,699; FK-866, n = 2,940``: the conditions that have a colour of their own in
    the figure (``condition_palette``), then how many are grey."""
    named = [f"{name}, n = {n:,}" for name, n in counts.items() if colours[name] != GREY]
    grey = len(counts) - len(named)
    more = [OVERALL["map, grey"].format(more=count(grey, "more condition"))] if grey else []
    return "; ".join([*named, *more])


def similarity_text(
    words: Words,
    control: bool,
    tested: tuple[bool, bool],
    repeats: int,
    dashes: bool,
    through: str = "",
) -> str:
    """Of the three figures on how similar the conditions are.
    ``control``: they are on its scale; ``tested``: whether B and C hold a p; ``dashes``: whether
    the panel of a p also holds a pair without one; ``through``: what † means, when it is
    drawn."""
    mixed = "fields" if words.fields else words("{many}")
    each = OVERALL["similar, each"] if repeats > 1 else ""
    within = OVERALL["similar, mixed" if tested[0] else "similar, too few"]
    key = OVERALL["similar, dashes"] if dashes else ""
    return words(
        OVERALL["similar"],
        repeats=count(repeats, "biological repeat"),
        scale=OVERALL["scale, control" if control else "scale"],
        mean=OVERALL["similar, mean"] if repeats > 1 else "",
        mixed=mixed,
        through=through,
        within=within.format(mixed=mixed, each=each),
        across=OVERALL["similar, tested" if tested[1] else "similar, not tested"],
        key=key + (OVERALL["similar, green"] if any(tested) else ""),
    )


def heatmap_text(
    many: str,
    against: str,
    divided: str,
    marks: str,
    clustered: str,
    same: str = "",
    written: bool = True,
) -> str:
    """Of every feature against the control, its values ``divided`` by it (where its mean is
    taken; empty: not divided); ``clustered``: how (``clustering_words``); ``same``: that each
    repeat gives as many observations (``legend_text.same_text``); ``marks``: what the
    marks mean (``marks_text``); ``written``: whether the squares hold their numbers and marks."""
    mean_of = CONDITIONS["each control"] if against == "its control" else against
    said = (
        CONDITIONS["heatmap"]
        .format(
            against=against,
            cap=f"{D_CAP:g}",
            many=many,
            divided=CONDITIONS["divided"].format(against=mean_of, where=divided) if divided else "",
            same=same,
            shown=CONDITIONS["written" if written else "unwritten"],
            marks=marks if written else "",
        )
        .rstrip()
    )
    return f"{said} {clustered}" if clustered else said


def fold_text(against: str, marks: str, clustered: str, written: bool, full: float) -> str:
    """``heatmap_text`` of the fold changes, in full colour at ``full`` times the control."""
    said = CONDITIONS["heatmap, fold"].format(
        against=against,
        mean_of=CONDITIONS["each control"] if against == "its control" else against,
        shown=CONDITIONS["written" if written else "unwritten"],
        marks=marks if written else "",
        full=f"{full:g}",
        low=f"{1 / full:g}",
    )
    return f"{said.rstrip()} {clustered}".rstrip()


def marks_text(
    many: str, marks: str, test: str, repeats: str, absent: str, fold: bool = False
) -> str:
    """What the ``marks`` that a heatmap draws mean: ● and ✓ (the ``test`` on the means of the
    ``repeats``; ``fold``: the only one); without ``repeats``, why there is no such test
    (``absent``)."""
    ticks = "ticks, fold" if fold else "ticks" if "●" in marks else "ticks, no dots"
    said = [CONDITIONS["dots"].format(many=many)] if "●" in marks else []
    if "✓" in marks:
        said.append(CONDITIONS[ticks].format(many=many, test=test, repeats=repeats))
    corrected = [CONDITIONS["corrected"]] if said else []
    return " ".join([*said, *([] if repeats else [absent]), *corrected])


def clustering_words(conditions: bool, rows: str = "") -> str:
    """The type of clustering behind the clustered order, and its distances (``conditions``: they
    are clustered too; ``rows``: ``, tables`` when they are not features)."""
    kinds = (f"clustered{rows}", "clustered conditions")[: 1 + conditions]
    return " ".join(CONDITIONS[kind] for kind in kinds)


def moves_text(words: Words, have: str, medians: bool) -> str:
    """Of how much each result moves with the number of fields; ``medians``: whether a figure
    draws a median."""
    said = section("plan").legends
    return words(said["moves"], have=have, lines=said["with medians" if medians else "one line"])


__all__ = [
    "buttons",
    "clustering_words",
    "fold_text",
    "heatmap_text",
    "legend_text",
    "map_text",
    "marks_text",
    "moves_text",
    "neighbours_text",
    "printed",
    "save",
    "similarity_text",
]
