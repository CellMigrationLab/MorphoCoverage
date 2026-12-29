"""“Which conditions are more similar to each other?”, under the page's maps (private;
``html_report``; owner, 28 December 2026).

Three small figures side by side, which the page's script draws and enlarges
(``_html_similar_script``): A, the distance between every two conditions over all the features,
with their tree; B, its exploratory p; C, its reproducible p
(``report.results["similarity"]``, ``_similarity``). The answer names the closest and the furthest
pair (``answers.overall``), the legend says how each is made, and the numbers are a CSV.

``Clusters`` is what the heatmap of every feature draws in its clustered order: the tree of the
features, the groups that say nearly the same, and the order of the conditions here.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._wording import count, listing, percent
from ..plots_overview import similarity_figure
from ..plots_pairwise import format_p, p_shade
from ..sampling_unit._condition_similarity import (
    ALIKE,
    TRUSTED,
    Similarity,
    Tree,
    feature_groups,
)
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ._html_data import data_buttons, json_island, write_csv
from ._html_render import legend_box, legend_line
from ._html_static import CLUSTERING, clustering_words, printed, similarity_text

CSV = "condition_similarity.csv"


def branches(tree: Tree, trusted: Sequence[bool]) -> list[dict[str, Any]]:
    """The tree's branches as the script draws them: the heights and places of the four corners
    of each, and whether it is ``trusted``."""
    corner = {leaf: (0.0, float(place)) for place, leaf in enumerate(tree.order)}
    drawn = []
    for k, (a, b, height, _leaves) in enumerate(tree.links):
        (low, first), (high, second) = corner[int(a)], corner[int(b)]
        top = round(float(height), 4)
        places = [first, first, second, second]
        drawn.append({"h": [low, top, top, high], "p": places, "s": bool(trusted[k])})
        corner[len(tree.order) + k] = (top, (first + second) / 2)
    return drawn


@dataclass(frozen=True)
class Clusters:
    """The clustered order of the heatmap: the ``features`` of the ``tree`` and the
    ``similar`` conditions (``None``: they keep their order)."""

    features: list[str]
    tree: Tree
    similar: Similarity | None
    control: Any

    def data(self, features: Sequence[Any], conditions: Sequence[Any]) -> dict[str, Any]:
        """What the script reads beside the values of ``features`` by ``conditions``: the order of
        both (``None`` for the control, a grey column), their trees and where a group ends. A
        feature outside the tree comes last."""
        place = {str(f): i for i, f in enumerate(features)}
        inside = [place[self.features[leaf]] for leaf in self.tree.order]
        rows = [*inside, *(i for i in range(len(features)) if i not in set(inside))]
        groups = feature_groups(self.tree)
        ordered = [groups[leaf] for leaf in self.tree.order]
        cuts = [i for i in range(1, len(ordered)) if ordered[i] != ordered[i - 1]]
        cuts += [len(ordered)] if len(rows) > len(ordered) else []
        near = [height <= 1.0 - ALIKE for height in self.tree.links[:, 2]]
        cols: list[int | None] = list(range(len(conditions)))
        above: list[dict[str, Any]] = []
        found = self.similar
        if found is not None and set(conditions) == set(found.conditions) - {self.control}:
            at = {c: i for i, c in enumerate(conditions)}
            cols = [at.get(found.conditions[leaf]) for leaf in found.tree.order]
            above = branches(found.tree, found.trusted)
        return {
            "rows": rows,
            "cols": cols,
            "control": str(self.control),
            "tree": branches(self.tree, near),
            "above": above,
            "cuts": cuts,
        }

    def legend(self, many: str) -> tuple[str, str]:
        """How the clustered order of the heatmap is made, for its legend."""
        groups = len(set(feature_groups(self.tree)))
        once = " Each such group counts once in the distance between conditions."
        how = clustering_words(self.similar is not None)
        lines = legend_line("Type", f"{how[:1].upper()}{how[1:]}")
        lines += legend_line(
            "Rows",
            f"Features that rise and fall together in the {html.escape(many)} stand side by side: "
            "the shorter the branch that joins them, the closer they are.",
        )
        if self.similar is not None:
            lines += legend_line(
                "Columns",
                "Similar conditions stand side by side, by their distance over all the features: "
                "see “Which conditions are more similar to each other?”. Grey: the control.",
            )
        lines += legend_line(
            "Lines",
            "Features between two lines (blue branches) say nearly the same: a correlation of "
            f"about {ALIKE:g} or more ({count(len(self.features), 'feature')}, "
            f"{count(groups, 'group')}).{once if self.similar is not None else ''}",
        )
        lines += legend_line(
            "",
            "Only the order changes, not the values. It is not a test: a tree always draws groups.",
        )
        return "“Clustered”: how the order is made", lines


def similar_section(result: Any, folder: Path) -> tuple[str, Clusters | None]:
    """The figures of how similar the conditions are (empty without one), its CSV in ``folder``, and
    the clustered order of the heatmap."""
    held = result.results.get("similarity")
    if held is None:
        return "", None
    found, clusters = held.found, None
    if held.tree is not None:
        clusters = Clusters(held.features, held.tree, found, held.control)
    if found is None:
        return "", clusters
    shown = len(found.conditions) + len(found.apart)
    left = "" if shown == held.conditions else _only(shown, held.conditions, held.control)
    markup = _markup(found, held.control, left, folder, held.tables)
    text = similarity_text(
        result.said.words, held.control is not None, bool(found.reproducible()[1])
    )
    return markup + printed(_static(found), folder, text), clusters


def _only(shown: int, every: int, control: Any) -> str:
    """Which conditions are compared when they are too many to draw."""
    of = "the control and those furthest from it" if control is not None else "the furthest apart"
    return f"{shown} of {every} conditions: {of}."


def _legend(found: Similarity, control: Any, tables: int) -> str:
    """How each figure is made and reads."""
    scale = "the control's SD" if control is not None else "the SD within the conditions"
    counted = f"{count(found.features, 'feature')} in {count(found.groups, 'group')}"
    alike = f"Features that say nearly the same count once ({counted})."
    alike += " Each feature table counts the same." if tables > 1 else ""
    lines = [
        legend_line(
            "A",
            f"The distance over all the features, in {scale}, the mean of the repeats. 0: no "
            f"further apart than when the fields of both are mixed. {alike}",
        ),
        legend_line(
            "Tree",
            f"The closest conditions are joined first ({CLUSTERING}). It is not a test: a tree "
            f"always draws "
            f"groups. Blue: the branch comes back in {percent(TRUSTED)} or more when the fields "
            "are drawn again. Trust only these.",
        ),
        legend_line(
            "B",
            "Exploratory: the fields of both conditions are mixed at random in each repeat. "
            "Green: p of 0.05 or less. Risk of false positives when repeats are different.",
        ),
        legend_line(
            "C",
            "Reproducible: is the distance larger than chance across the repeats? A t-test on the "
            "repeats. The features that differ can be others in each repeat. Green: p of 0.05 or "
            "less.",
        ),
    ]
    if found.through.any():
        name = html.escape(str(control))
        lines.append(
            legend_line(
                "†",
                f"Never in the same repeat: the distance goes through {name} and can hold a "
                "difference between the repeats. No test.",
            )
        )
    held = np.tril(~found.through, -1)  # each pair that a repeat holds, once
    untested = {"B": found.p, "C": found.p_repeats}
    why = {"B": "too few fields to mix", "C": f"fewer than {MIN_REPEATS} repeats hold both"}
    dashes = [f"{key}: {why[key]}" for key, p in untested.items() if np.isnan(p[held]).any()]
    if dashes:
        lines.append(legend_line("–", f"Not tested. {'. '.join(dashes)}."))
    how = "<p>Point at a square for its numbers. Enlarge a figure to read them all.</p>"
    return legend_box(("", how + "".join(lines)))


def _markup(found: Similarity, control: Any, left: str, folder: Path, tables: int) -> str:
    """The section: the three figures, their legend and their numbers."""
    notes = [left]
    if found.apart:
        named = listing([str(c) for c in found.apart], 6)
        notes.append(f"Not compared: {named} (fewer than 2 fields, or no repeat shared).")
    panels = "".join(
        f'<div class="viz sim" data-panel="{key}"><h4>{letter} &nbsp;{title}</h4>'
        f'<p class="note">{how}</p><button type="button" class="dl full">Enlarge</button>'
        '<div class="sim-plot"></div></div>'
        for key, letter, title, how in (
            ("distance", "A", "How far apart?", "Distance in SD. Dark: similar."),
            ("p", "B", "Told apart?", "Exploratory p."),
            ("p_repeats", "C", "Reproducible?", "p on the repeats."),
        )
    )
    files = [(write_csv(found.table(), folder, CSV), "Data (CSV)")]
    return (
        "".join(f'<p class="note">{html.escape(note)}</p>' for note in notes if note)
        + f'<div class="sims">{panels}</div>{_legend(found, control, tables)}'
        + f'<p class="tools">{data_buttons(files)}</p>'
        + '<script type="application/json" id="similar-data">'
        + json_island(_figure_data(found, control))
        + "</script>"
    )


def _static(found: Similarity) -> dict[str, tuple[Any, str]]:
    """The three figures as one static figure, by file name."""
    order = np.asarray(found.tree.order)
    here = np.ix_(order, order)
    panels = {
        key: np.asarray(getattr(found, key), dtype=float)[here]
        for key in ("distance", "p", "p_repeats")
    }
    names = [str(found.conditions[i]) for i in order]
    figure = similarity_figure(names, panels, branches(found.tree, found.trusted))
    return {"condition_similarity": (figure, "How similar the conditions are")}


def _figure_data(found: Similarity, control: Any) -> dict[str, Any]:
    """What the script draws, the conditions in the tree's order, each pair once."""
    order, n = found.tree.order, len(found.tree.order)
    data: dict[str, Any] = {
        key: {"z": [[None] * n for _ in range(n)], "text": [[""] * n for _ in range(n)]}
        for key in ("distance", "p", "p_repeats")
    }
    hover = [[""] * n for _ in range(n)]
    for a in range(n):
        for b in range(a):
            pair = order[a], order[b]
            far, through = float(found.distance[pair]), bool(found.through[pair])
            data["distance"]["z"][a][b] = round(far, 4)
            data["distance"]["text"][a][b] = f"{far:.2f}{'†' if through else ''}"
            said = {}
            for key in ("p", "p_repeats"):
                p = float(getattr(found, key)[pair])
                said[key] = format_p(p) if np.isfinite(p) else "–"
                data[key]["z"][a][b] = round(float(p_shade(p)), 3)
                data[key]["text"][a][b] = said[key]
            first, second = (str(found.conditions[i]) for i in pair)
            tests = (
                f"never in one repeat: through {control}, no p"
                if through
                else f"exploratory p {said['p']}\nreproducible p {said['p_repeats']}"
            )
            hover[a][b] = f"{first} and {second}\ndistance {far:.2f} SD\n{tests}"
    return {
        "names": [str(found.conditions[i]) for i in order],
        **data,
        "hover": hover,
        "tree": branches(found.tree, found.trusted),
        "support": [percent(share) for share in found.support[:-1]],
    }


__all__ = ["Clusters", "similar_section"]
