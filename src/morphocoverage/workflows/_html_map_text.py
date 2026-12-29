"""The words around the page's maps (private; ``_html_maps``): the comparison of the feature
tables under the maps, what the line under each map says, the centred view, each table's
share of the combined map's axes, and why a page has no map.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from .._wording import count, listing, percent
from ..embedding import MIN_FEATURES, Embedding
from ..feature_tables import EXPLAINABLE
from ..plots_overview import Bar, neighbours_figure
from ..separation import Separation, lift
from ._contrasts import left_out_sentence
from ._feature_space import space_names
from ._html_render import legend_box, legend_line
from ._html_static import legend_text, neighbours_text, printed
from .answers import overall
from .answers.words import Words

# The conditions drawn in "How different does each condition look?", the clearest first.
ALIKE_ROWS = 12

# The Normalisation menu: the normalised view first, then the raw values, the centred last.
# The methods behind the Normalised button, named by what they do.
METHOD_WORDS = {
    "raw": "Raw",
    "normalised": "Divided by the control mean",
    "centred": "Minus the repeat median",
}
# The button when a method is alone.
METHOD_NAMES = {"normalised": "Normalised", "centred": "Centred per repeat"}
# In the legend of the map, after what it is of; in the menu and in Details.
VIEW_WORDS, VALUE_HELP = overall.TEXT.views, overall.TEXT.view_help
VIEW_ORDER = {"normalised": 0, "raw": 1, "centred": 2}


def centred_note(line: str = "") -> str:
    """What the centred view removes, and the centring used (``_feature_space.centring_line``:
    which conditions set the centre, the repeats left uncentred; owner, 2026-10-06, audit 8)."""
    return " ".join(p for p in (overall.TEXT.centred, line) if p)


def combined_words(columns: dict[str, int], explainable: Sequence[str] = ()) -> str:
    """The combined map's columns in words: ``17 explainable features and 768 columns of 2
    other tables, standardised, each table given the same weight``
    (``explainable``: the names of the tables of explainable features, when several)."""
    named = {EXPLAINABLE, *explainable}
    own = count(sum(c for n, c in columns.items() if n in named), "explainable feature")
    others = {n: c for n, c in columns.items() if n not in named}
    if not others:  # the explainable features alone, weighted across their tables
        return overall.TEXT.combined["explainable"].format(own=own, n=len(columns))
    tables = f"{len(others)} other tables" if len(others) > 1 else f"the table {next(iter(others))}"
    held = count(sum(others.values()), "column")
    return overall.TEXT.combined["others"].format(own=own, columns=held, tables=tables)


def share_lines(shares: dict[str, list[float]], explained: tuple[float, float]) -> list[str]:
    """Each shown axis of the combined map with each table's share of it: ``PC1: explainable
    42%, DINOv2 58%.`` (an axis that holds no variance left out)."""
    lines = []
    for axis in range(2):
        if explained[axis] <= 0:
            continue
        named = ", ".join(f"{name} {percent(values[axis])}" for name, values in shares.items())
        lines.append(f"PC{axis + 1}: {named}.")
    return lines


def _row(r: Any, name: str) -> str:
    """One row of the comparison: a space's columns, its scores by condition and repeat."""
    by_repeat = (
        f'<td class="num">{percent(r.repeat_share)}</td>'
        f'<td class="num">{percent(r.repeat_chance)}</td>'
        if r.conditions
        else '<td class="num">–</td><td class="num">–</td>'
    )
    return (
        f'<tr><td>{html.escape(name)}</td><td class="num">{r.features}</td>'
        f'<td class="num">{percent(r.share)}</td><td class="num">{percent(r.chance)}</td>'
        f'<td class="num">{r.repeats}</td>{by_repeat}</tr>'
    )


def comparison_table(found: Separation | None) -> str:
    """The feature tables side by side under the maps, the most separating first, the
    combined space apart (it joins the others, so it is not ranked among them), and the
    tables where the repeats separate more than the conditions, said plainly (owner,
    2026-10-06)."""
    if found is None or not found.spaces["repeats"].any():
        return ""
    ranked, apart = found.ranked()
    rows = "".join(_row(r, str(r.space)) for r in ranked.itertuples())
    rows += "".join(
        _row(r, f"{r.space}: all the tables at once, not ranked") for r in apart.itertuples()
    )
    batch = [str(name) for name in found.spaces["space"] if found.repeats_first(str(name))]
    said = html.escape(overall.TEXT.repeats_apart.format(tables=", ".join(batch)))
    said = f"<p>{said}</p>" if batch else ""
    return (
        "<p><strong>How far the conditions and the repeats separate in each feature table"
        "</strong></p>"
        '<div class="table-wrap"><table><thead><tr><th>feature table</th><th>columns</th>'
        "<th>neighbours sharing the condition</th><th>by chance</th><th>repeats</th>"
        "<th>sharing the repeat, within a condition</th><th>by chance</th></tr>"
        f"</thead><tbody>{rows}</tbody></table></div>{said}"
    )


def _space_row(found: dict[str, Any], view: str, space: str) -> Any:
    """The scores of ``space`` with the values ``view``; ``None`` when they are not counted."""
    held = found.get(view)
    rows = held.spaces[held.spaces["space"].eq(space)] if held is not None else pd.DataFrame()
    return rows.iloc[0] if len(rows) and rows.iloc[0]["repeats"] else None


class Neighbours(NamedTuple):
    """How alike the observations of each condition are: the ``answer``, the figure (``markup``),
    its Details, and what its static figure draws; all empty when it is not
    counted."""

    answer: str = ""
    markup: str = ""
    details: str = ""
    bars: Sequence[Bar] = ()

    def under(self, table: str, how: str, folder: Path) -> Neighbours:
        """With what is under the figure (its files in ``folder``) and, in Details, the ``table``
        of every kind of values and ``how`` it is counted."""
        details = f"{table}<p>{html.escape(how)}</p>"
        if not self.bars:
            return self._replace(details=details)
        drawn = {"neighbours": (neighbours_figure(self.bars), "Closest neighbours")}
        markup = self.markup + printed(drawn, folder)
        return self._replace(markup=markup, details=details)


NO_NEIGHBOURS = Neighbours()


def neighbours_part(
    found: dict[str, Any], view: str, space: str, words: Words, colours: dict[str, str]
) -> Neighbours:
    """How alike the observations of each condition are, against chance, on the map shown first
    (``view``: its values, ``space``: its feature table): the answer (``answers.overall``) and
    its figure, a bar for each condition with its legend. A description, as ``separation``: it
    calls no condition different."""
    row, held = _space_row(found, view, space), found.get(view)
    rows = getattr(held, "conditions", None)
    rows = pd.DataFrame() if rows is None else rows[rows["space"].eq(space)]
    if row is None or not len(rows):
        return NO_NEIGHBOURS
    bars = []
    for name, mine in rows.groupby(rows["condition"].astype(str), sort=False):
        share, chance = float(mine["share"].median()), float(mine["chance"].median())
        bars.append((lift(share, chance), name, share, chance, list(mine["share"])))
    bars.sort(key=lambda bar: -bar[0])
    lines = "".join(
        f'<tr><td><span class="swatch" style="background:{colours.get(name, "#9e9e9e")}">'
        "</span>"
        f'{html.escape(name)}</td><td><span class="alike"><span class="bar" style="width:'
        f'calc({share:.4f} * 100%);background:{colours.get(name, "#9e9e9e")}"></span>'
        + "".join(f'<i style="left:calc({s:.4f} * 100%)"></i>' for s in repeats if len(repeats) > 1)
        + f'<span class="mark" style="left:calc({chance:.4f} * 100%)"></span></span></td>'
        f"<td><strong>{percent(share)}</strong></td><td>{percent(chance)}</td></tr>"
        for _, name, share, chance, repeats in bars[:ALIKE_ROWS]
    )
    rest = len(bars) - ALIKE_ROWS
    more = f'<p class="note">And {rest} more.</p>' if rest > 0 else ""
    several = rows["group"].nunique() > 1
    legend = legend_line("▬", f"The share{' (median of the repeats)' if several else ''}.")
    legend += legend_line("●", "One repeat.") if several else ""
    legend += legend_line("┃", "By chance.")
    paper = html.escape(neighbours_text(words, view, space, int(rows["group"].nunique())))
    figure = (
        '<div class="table-wrap"><table class="alikes"><thead><tr><th>condition</th>'
        "<th>neighbours from its own condition</th><th>share</th><th>by chance</th></tr></thead>"
        f"<tbody>{lines}</tbody></table></div>{more}"
        + legend_box(("", legend), more=legend_text(paper))
    )
    return Neighbours(
        overall.neighbours(words, float(row["share"]), float(row["chance"])),
        figure,
        bars=[Bar(b[1], b[2], b[3], b[4], colours.get(b[1], "#9e9e9e")) for b in bars],
    )


def separation_table(found: dict[str, Any]) -> str:
    """The same for each kind of values, when the page has one map: a row each, with the
    repeats within a condition."""
    rows = [
        _row(row, view)
        for view, held in found.items()
        if held is not None
        for row in held.spaces.itertuples()
        if row.repeats
    ]
    if not rows:
        return ""
    heads = (
        "values",
        "features",
        "neighbours from the same condition",
        "by chance",
        "repeats",
        "neighbours from the same repeat, within a condition",
        "by chance",
    )
    head = "".join(f"<th>{h}</th>" for h in heads)
    return (
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}'
        "</tbody></table></div>"
    )


def divided_words(setup: Any, fovs: pd.DataFrame) -> str:
    """How the normalised values are divided; with several controls, each condition by its
    own control, the conditions left out named once (owner, 2026-10-05)."""
    if setup.own_references is None:
        return overall.TEXT.batch["one control"]
    left = left_out_sentence(setup, fovs)
    return overall.TEXT.batch["own controls"] + (f"; {left}" if left else "")


def unmapped_note(setup: Any, mapped: dict[str, Embedding]) -> str:
    """The feature spaces of ``MIN_FEATURES`` columns or more without a map, as fewer of them
    vary, in one sentence; empty when each has its map."""
    absent = [
        name
        for name, (columns, _) in space_names(setup).items()
        if len(columns) >= MIN_FEATURES and name not in mapped
    ]
    if not absent:
        return ""
    why = overall.TEXT.no_map.format(names=listing(absent, 4))
    return f'<p class="note">{html.escape(why)}</p>'


def batch_words(
    setup: Any, fovs: pd.DataFrame, unnormalisable: str | None, views: tuple[bool, bool]
) -> str:
    """The maps' note, as markup: which view takes a batch between repeats out, among the
    ``views`` the page shows (the normalised one, the centred one); normalised values the
    page does not show are never said to take it out."""
    normalised, centred = views
    said = overall.TEXT.batch
    if not setup.columns:  # an embedding-only report: the tables are never divided
        # The map's view; the separation by condition compares within each repeat already.
        return said["centred" if centred else "not centred"]
    if unnormalisable is not None:
        return said["not normalised"].format(why=html.escape(unnormalisable))
    if not normalised:  # no control read: none declared or paired
        return said["no control"]
    return said["normalised"].format(divided=html.escape(divided_words(setup, fovs), quote=False))
