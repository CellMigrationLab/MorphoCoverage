"""“Which conditions are more similar to each other?”, under the page's maps (private;
``html_report``; owner, 28 December 2026).

Three small figures side by side, which the page's script draws and enlarges
(``_html_similar_script``): A, the distance between every two conditions over all the features,
with their tree; B, its exploratory p; C, its reproducible p
(``sampling_unit._condition_similarity``). The answer above names the most similar and the most
different pair, the legend says how each is made, and the numbers are a CSV. Past
``MOST_CONDITIONS`` conditions, the control and those furthest from it.

``Clusters`` is what the heatmap of every feature draws in its clustered order: the tree of the
features, the groups that say nearly the same, and the order of the conditions here.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .._unpaired_declared import UNPAIRED_DESIGN
from .._wording import count, listing, percent
from ..metadata import CONDITION_COLUMN, REPEAT_COLUMN, sorted_labels
from ..plots_pairwise import format_p, p_shade
from ..sampling_unit._condition_similarity import (
    ALIKE,
    MIN_CONDITIONS,
    TRUSTED,
    Observed,
    Similarity,
    Tree,
    condition_similarity,
    feature_groups,
    feature_tree,
    furthest,
    scaled,
)
from ..sampling_unit.contrast_repeats import MIN_REPEATS
from ..schema import validate_input_tables
from ..statistics import ALPHA
from ._feature_space import space
from ._html_data import data_buttons, json_island, write_csv
from ._html_render import legend_box, legend_line
from ._missing_features import read_together
from ._pairing import paired_inputs

QUESTION = "Which conditions are more similar to each other?"
CSV = "condition_similarity.csv"
# As many conditions as the figures stay readable with.
MOST_CONDITIONS = 20
# As few features as a clustered order says something of.
MIN_CLUSTERED = 3
NOT_COMPARED = (
    f"Not compared: this needs {MIN_CONDITIONS} conditions or more with at least 2 fields each "
    "in the same repeat."
)

# Repeats that cannot be matched between conditions: a distance would hold theirs too.
NOT_PAIRED = (
    "Not compared: the repeats of the conditions could not be paired, so a difference between "
    "two conditions could be one between their repeats."
)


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
            above = branches(found.tree, _trusted(found))
        return {
            "rows": rows,
            "cols": cols,
            "control": str(self.control),
            "tree": branches(self.tree, near),
            "above": above,
            "cuts": cuts,
        }

    @property
    def legend(self) -> str:
        """The legend of the clustered order, shown with it."""
        groups = len(set(feature_groups(self.tree)))
        once = " Each such group counts once in the distance between conditions."
        lines = legend_line(
            "Lines",
            "Features between two lines (blue branches) say nearly the same: a correlation of "
            f"about {ALIKE:g} or more ({count(len(self.features), 'feature')}, "
            f"{count(groups, 'group')}).{once if self.similar is not None else ''}",
        )
        lines += legend_line("Trees", "Similar features stand together, and so do conditions.")
        return f'<div class="hm-clustered" hidden>{legend_box(("", lines))}</div>'


class Similar(NamedTuple):
    """The section under the maps (empty without one) and the heatmap's clustered order."""

    markup: str
    clusters: Clusters | None


NOTHING = Similar("", None)


def _trusted(found: Similarity) -> list[bool]:
    """The branches to trust; the last one holds every condition and says nothing."""
    last = len(found.support) - 1
    return [bool(share >= TRUSTED and k < last) for k, share in enumerate(found.support)]


def similar_section(
    result: Any, objects: pd.DataFrame, fovs: pd.DataFrame, folder: Path
) -> Similar:
    """The section and the clustered order (see the module), its CSV in ``folder``."""
    paired = paired_inputs(objects, fovs, result.setup)
    setup = read_together(paired.setup)
    columns, blocks = space(setup)
    data = validate_input_tables(
        paired.objects, fovs=paired.fovs, feature_cols=columns, **setup.common
    )
    frame = data.objects
    if CONDITION_COLUMN not in frame or REPEAT_COLUMN not in frame:
        return NOTHING
    condition, repeat = (frame[c].to_numpy(object) for c in (CONDITION_COLUMN, REPEAT_COLUMN))
    field = frame.groupby(list(data.fov_key), dropna=False).ngroup().to_numpy()
    control = (setup.single_control or {}).get(CONDITION_COLUMN)
    with np.errstate(invalid="ignore", divide="ignore"):  # fallback: no spread: NaN, left out
        z = scaled(data.feature_matrix(), condition, repeat, control)
    every = sorted_labels(pd.Series(condition), control)
    others = [c for c in every if c != control]
    shown = every
    if len(every) > MOST_CONDITIONS:
        most = MOST_CONDITIONS - (len(every) - len(others))
        near = set(furthest(z, condition, field, others, most))
        shown = [c for c in every if c == control or c in near]
    place = {c: i for i, c in enumerate(columns)}
    tables = [[place[c] for c in block] for block in (blocks or {"": columns}).values()]
    # As the tests of the report (``_pairing``): nothing is compared within unmatched repeats.
    matched = paired.refused is None and setup.design != UNPAIRED_DESIGN
    found = None
    if matched:
        found = condition_similarity(
            z, Observed(condition, repeat, field), conditions=shown, control=control, tables=tables,
            random_state=setup.random_state,
        )  # fmt: skip
    clusters = _clusters(result, z, place, found, control)
    if found is None:
        said = f"<h3>{QUESTION}</h3><p>{NOT_COMPARED if matched else NOT_PAIRED}</p>"
        return Similar(said if len(every) >= MIN_CONDITIONS else "", clusters)
    left = "" if shown == every else _only(len(shown), len(every), control)
    return Similar(_markup(found, control, left, folder, len(tables)), clusters)


def _clusters(
    result: Any, z: np.ndarray, place: dict[str, int], found: Similarity | None, control: Any
) -> Clusters | None:
    """The clustered order of the features tested one by one."""
    ranking = getattr(result.discovery, "ranking", None)
    if ranking is None or "feature" not in ranking:
        return None
    features = [str(f) for f in ranking["feature"] if f in place]
    if len(features) < MIN_CLUSTERED:
        return None
    tree = feature_tree(z[:, [place[f] for f in features]], result.setup.random_state)
    return Clusters(features, tree, found, control)


def _only(shown: int, every: int, control: Any) -> str:
    """Which conditions are compared when they are too many to draw."""
    of = "the control and those furthest from it" if control is not None else "the furthest apart"
    return f"{shown} of {every} conditions: {of}."


def _pairs(found: Similarity) -> list[tuple[int, int]]:
    """The pairs in one repeat, the most similar first."""
    pairs = [p for p in combinations(range(len(found.conditions)), 2) if not found.through[p]]
    return sorted(pairs, key=lambda p: found.distance[p])


def _named(found: Similarity, pair: tuple[int, int]) -> str:
    first, second = (html.escape(str(found.conditions[i])) for i in pair)
    return f"<strong>{first} and {second}</strong>: {found.distance[pair]:.2f} SD apart"


def _answer(found: Similarity) -> str:
    """The most similar pairs, the most different one, and how many differ reproducibly."""
    pairs = _pairs(found)
    if not pairs:
        return ""
    items = ""
    for pair in pairs[: min(3, max(1, len(pairs) // 4))]:
        p, said = found.p_repeats[pair], ""
        if np.isfinite(p):
            told = "still reproducibly different" if p <= ALPHA else "not told apart reproducibly"
            said = f", {told} (p {format_p(p)})"
        items += f"<li>{_named(found, pair)}{html.escape(said)}</li>"
    tested = [p for p in pairs if np.isfinite(found.p_repeats[p])]
    if tested:
        differ = sum(found.p_repeats[p] <= ALPHA for p in tested)
        proven = f"<strong>{differ} of {count(len(tested), 'pair')}</strong> "
        proven += "is" if differ == 1 else "are"
        proven += " reproducibly different."
        if differ < len(tested):
            proven += " The others are not reproducibly different below the threshold;"
            proven += " that does not show that they are alike."
    else:
        proven = f"Whether a difference is reproducible needs {MIN_REPEATS} repeats."
    return (
        f'<div class="answer"><p><strong>The most similar:</strong></p><ul>{items}</ul>'
        f"<p><strong>The most different:</strong> {_named(found, pairs[-1])}.</p>"
        f"<p>{proven}</p></div>"
    )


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
            "The closest conditions are joined first. It is not a test: a tree always draws "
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
            "Reproducible: is the distance larger than chance in every repeat? A t-test on the "
            "repeats. Green: p of 0.05 or less.",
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
    how = "<p>Point at a square for its numbers. Enlarge a figure to read them all.</p>"
    return legend_box(("", how + "".join(lines)))


def _markup(found: Similarity, control: Any, left: str, folder: Path, tables: int) -> str:
    """The section: the answer, the three figures, their legend and their numbers."""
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
    files = [(write_csv(_table(found), folder, CSV), "Data (CSV)")]
    return (
        f"<h3>{QUESTION}</h3>{_answer(found)}"
        + "".join(f'<p class="note">{html.escape(note)}</p>' for note in notes if note)
        + f'<div class="sims">{panels}</div>{_legend(found, control, tables)}'
        + f'<p class="tools">{data_buttons(files)}</p>'
        + '<script type="application/json" id="similar-data">'
        + json_island(_figure_data(found, control))
        + "</script>"
    )


def _table(found: Similarity) -> pd.DataFrame:
    """Every pair, the most similar first."""
    rows = [
        {
            "condition": found.conditions[i],
            "other_condition": found.conditions[j],
            "distance_sd": found.distance[i, j],
            "shared_repeats": found.repeats[i, j],
            "through_control": bool(found.through[i, j]),
            "p_exploratory": found.p[i, j],
            "p_repeats": found.p_repeats[i, j],
        }
        for i, j in combinations(range(len(found.conditions)), 2)
    ]
    return pd.DataFrame(rows).sort_values("distance_sd", kind="stable")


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
        "tree": branches(found.tree, _trusted(found)),
        "support": [percent(share) for share in found.support[:-1]],
    }


__all__ = ["Clusters", "Similar", "similar_section"]
