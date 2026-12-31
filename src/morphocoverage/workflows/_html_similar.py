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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._wording import count, listing, percent
from ..plots_overview import is_written, similarity_figure
from ..plots_pairwise import format_p, p_shade
from ..sampling_unit._condition_similarity import (
    ALIKE,
    Similarity,
    Tree,
    feature_groups,
)
from ..sampling_unit._text_bank import section
from ._html_choice import choice
from ._html_data import json_island, write_csv
from ._html_render import legend_box, legend_line
from ._html_static import clustering_words, legend_text, printed, similarity_text
from .answers.overall import TEXT
from .answers.overall import similar as similar_said
from .answers.words import capital

CSV = "condition_similarity.csv"
SWITCH = section("sources").choice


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
    """The clustered order of a heatmap: the ``features`` of the ``tree`` and the
    ``similar`` conditions (``None``: they keep their order); ``rows``: ``, tables`` when the rows
    are whole tables, for the texts."""

    features: list[str]
    tree: Tree
    similar: Similarity | None
    control: Any
    rows: str = ""

    def ordered(self, conditions: Sequence[Any]) -> bool:
        """Whether the ``conditions`` are clustered too: the similarity holds each of them."""
        found = self.similar
        return found is not None and set(conditions) == set(found.conditions) - {self.control}

    def words(self, conditions: Sequence[Any]) -> str:
        """How the clustered order is made and what its lines are, for a figure legend."""
        ordered, said = self.ordered(conditions), section("conditions").legends
        lines = [clustering_words(ordered, self.rows), said[f"clustered lines{self.rows}"]]
        if ordered:
            lines.append(said["conditions lines"])
        return " ".join(lines)

    def data(
        self, features: Sequence[Any], conditions: Sequence[Any], best: list[int | None]
    ) -> dict[str, Any]:
        """What the script reads beside the values of ``features`` by ``conditions``: the order of
        both (``None`` for the control, a grey column; ``best``: the conditions' own order), their
        trees and where a group ends. A feature outside the tree comes last."""
        place = {str(f): i for i, f in enumerate(features)}
        inside = [place[self.features[leaf]] for leaf in self.tree.order]
        rows = [*inside, *(i for i in range(len(features)) if i not in set(inside))]
        groups = feature_groups(self.tree)
        ordered = [groups[leaf] for leaf in self.tree.order]
        cuts = [i for i in range(1, len(ordered)) if ordered[i] != ordered[i - 1]]
        cuts += [len(ordered)] if len(rows) > len(ordered) else []
        near = [height <= 1.0 - ALIKE for height in self.tree.links[:, 2]]
        cols = best
        above: list[dict[str, Any]] = []
        found = self.similar
        if found is not None and self.ordered(conditions):
            at = {c: i for i, c in enumerate(conditions)}
            cols = [at.get(found.conditions[leaf]) for leaf in found.tree.order]
            cols += [None] if None in best and None not in cols else []
            above = branches(found.tree, found.trusted)
        return {
            "rows": rows,
            "cols": cols,
            "best": best,
            "tree": branches(self.tree, near),
            "above": above,
            "cuts": cuts,
        }

    def legend(
        self, many: str, conditions: Sequence[Any], transposed: bool = False
    ) -> tuple[str, str]:
        """How the clustered order of the heatmap of the ``conditions`` is made, for its legend;
        ``transposed``: they are its rows."""
        ordered, said = self.ordered(conditions), section("conditions").clustered
        how = clustering_words(ordered, self.rows)
        near = said[f"Lines{self.rows}"].format(
            features=count(len(self.features), "feature"),
            groups=count(len(set(feature_groups(self.tree))), "group"),
        )
        down, across = ("Columns", "Rows") if transposed else ("Rows", "Columns")
        lines = {
            "Type": capital(how),
            down: said[f"Rows{self.rows}"].format(many=html.escape(many)),
        }
        if self.similar is not None and ordered:
            lines[across] = said["Columns"]
            near += f" {said['once']}" * (not self.rows)
        lines |= {"Lines": near, "": said["order"]}
        return said["title"], _lines(lines)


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
    left = ""
    if shown != held.conditions:  # too many to draw
        which = "furthest apart" if held.control is None else "furthest from the control"
        left = TEXT.similar[which].format(shown=shown, every=held.conditions)
    pair = np.tril_indices(len(found.conditions), -1)
    tested = bool(np.isfinite(found.p[pair]).any()), bool(found.reproducible()[1])
    drawn = zip((found.p, found.p_repeats), tested, strict=True)
    dashes = any(np.isnan(p[pair]).any() for p, held in drawn if held)
    repeats = int(found.repeats.max())
    marked = found.through.any() and is_written(*found.through.shape)
    through = f" {TEXT.legends['similar, †'].format(control=held.control)}" if marked else ""
    scaled = held.control is not None
    text = similarity_text(result.said.words, scaled, tested, repeats, dashes, through)
    if held.alone:
        text += f" {TEXT.legends['similar, alone'].format(tables=listing(list(held.alone), 4))}"
    paper = legend_text(html.escape(text))
    choice = _choice(held, result.said.words)
    return _markup(held, left, folder, paper, choice), clusters


def _choice(held: Any, words: Any) -> str:
    """The switch between every table together and each one alone, with the answer of the one
    shown (``held``: ``_similarity.ConditionsAlike``); empty with one table."""
    panels = [(SWITCH["together"], "")]
    for name, found in held.alone.items():
        said = SWITCH["alone"].format(
            table=name, answer=similar_said(words, replace(held, found=found))
        )
        panels.append((name, f'<p class="note">{html.escape(said)}</p>'))
    return choice(panels, "sim-choice")


def _lines(lines: dict[str, str]) -> str:
    """The lines of a legend, by symbol."""
    return "".join(legend_line(symbol, text) for symbol, text in lines.items())


def _legend(held: Any, paper: str) -> str:
    """How each figure is made and reads, and the text for a ``paper``."""
    said, found, control = TEXT.similar, held.found, held.control
    lines = {key: said[key] for key in ("A", "Tree", "B", "C")}
    lines["A"] = said["A"].format(
        scale="the control's SD" if control is not None else "the SD within the conditions",
        features=count(found.features, "feature"),
        groups=count(found.groups, "group"),
        tables=said["tables"].format(Weight=capital(held.weight)) if held.weight else "",
    )
    if found.through.any():
        lines["†"] = said["†"].format(control=html.escape(str(control)))
    pairs = np.tril(~found.through, -1)  # each pair that a repeat holds, once
    untested = {"B": found.p, "C": found.p_repeats}
    why = [said[f"not tested {key}"] for key, p in untested.items() if np.isnan(p[pairs]).any()]
    if why:
        lines["–"] = " ".join(["Not tested.", *why])
    if held.alone:
        lines[""] = said["compare"]
    return legend_box(("", f"<p>{said['how']}</p>{_lines(lines)}"), more=paper)


def _table(held: Any) -> pd.DataFrame:
    """Every pair; with several tables, of them together and then of each one alone."""
    if not held.alone:
        return held.found.table()
    every = {SWITCH["together"]: held.found, **held.alone}
    tables = {name: found.table() for name, found in every.items()}
    return pd.concat(tables, names=["features"]).reset_index("features")


def _markup(held: Any, left: str, folder: Path, paper: str, choice: str) -> str:
    """The section: the ``choice`` of a table, the three figures, their legend with the text for a
    ``paper``, their files."""
    found, notes = held.found, [left]
    if found.apart:
        named = listing([str(c) for c in found.apart], 6)
        notes.append(TEXT.similar["apart"].format(names=named))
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
    files = [(write_csv(_table(held), folder, CSV), "Data (CSV)")]
    return (
        "".join(f'<p class="note">{html.escape(note)}</p>' for note in notes if note)
        + f'{choice}<div class="sims">{panels}</div>{_legend(held, paper)}'
        + printed(_statics(held), folder, files)
        + '<script type="application/json" id="similar-data">'
        + json_island(_page_data(held))
        + "</script>"
    )


def _page_data(held: Any) -> dict[str, Any]:
    """What the script draws: every table together and, in ``others``, each one alone."""
    data = _figure_data(held.found, held.control)
    if held.alone:
        data["others"] = [_figure_data(found, held.control) for found in held.alone.values()]
    return data


def _statics(held: Any) -> dict[str, tuple[Any, str]]:
    """The static figures by file name, each with what it shows."""
    if not held.alone:
        return {"condition_similarity": (_static(held.found), "")}
    figures = {"condition_similarity": (_static(held.found), SWITCH["together"])}
    for i, (name, found) in enumerate(held.alone.items(), start=1):
        figures[f"condition_similarity_{i}"] = _static(found), name
    return figures


def _static(found: Similarity) -> Any:
    """The three figures as one static figure."""
    order = np.asarray(found.tree.order)
    here = np.ix_(order, order)
    panels = {
        key: np.asarray(getattr(found, key), dtype=float)[here]
        for key in ("distance", "p", "p_repeats", "through")
    }
    names = [str(found.conditions[i]) for i in order]
    return similarity_figure(names, panels, branches(found.tree, found.trusted))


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
                TEXT.similar["† hover"].format(control=control)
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
