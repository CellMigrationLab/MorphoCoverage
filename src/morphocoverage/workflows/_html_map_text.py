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
from ..sampling_unit._text_bank import section
from ..separation import Separation, lift
from ._contrasts import left_out_sentence
from ._feature_space import space_names
from ._html_choice import choice
from ._html_render import legend_box, legend_line
from ._html_static import legend_text, neighbours_text, printed
from .answers import overall
from .answers.words import Words, capital

SWITCH = section("sources").choice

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


def combined_words(columns: dict[str, int], explainable: Sequence[str] = ()) -> str:
    """The combined map's columns in words: ``17 explainable features and 768 columns of 2
    other tables, standardised, each table given the same weight``
    (``explainable``: the names of the tables of explainable features, when several)."""
    named = {EXPLAINABLE, *explainable}
    explained = sum(c for n, c in columns.items() if n in named)
    own = count(explained, "explainable feature")
    others = {n: c for n, c in columns.items() if n not in named}
    if not others:  # the explainable features alone, weighted across their tables
        return overall.TEXT.combined["explainable"].format(own=own, n=len(columns))
    tables = f"{len(others)} other tables" if len(others) > 1 else f"the table {next(iter(others))}"
    held = count(sum(others.values()), "column")
    if not explained:  # an embedding-only report
        return overall.TEXT.combined["none"].format(
            columns=held, n=len(others), tables=listing(list(others), 4)
        )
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
    joined = overall.TEXT.combined_row
    rows += "".join(_row(r, joined.format(space=r.space)) for r in apart.itertuples())
    batch = [str(name) for name in found.spaces["space"] if found.repeats_first(str(name))]
    said = html.escape(overall.TEXT.repeats_apart.format(tables=", ".join(batch)))
    said = f"<p>{said}</p>" if batch else ""
    head = "".join(f"<th>{h}</th>" for h in overall.TEXT.spaces_heads)
    return (
        f"<p><strong>{overall.TEXT.spaces_title}</strong></p>"
        f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{rows}</tbody></table></div>{said}"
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

    def with_files(self, folder: Path, name: str = "neighbours") -> str:
        """The figure and the row of its files (``name``, in ``folder``) under it."""
        if not self.bars:
            return self.markup
        return self.markup + printed({name: (neighbours_figure(self.bars), "")}, folder)


NO_NEIGHBOURS = Neighbours()


def neighbours_of_each(
    found: dict[str, Any], view: str, spaces: Sequence[str], drawn: tuple[Words, dict[str, str]],
    folder: Path,
) -> Neighbours:  # fmt: skip
    """The closest neighbours on the map shown first (``neighbours_part``: the first of ``spaces``,
    the values ``view``), with the switch to each other table alone, its values as measured where
    it has no others; the files in ``folder``."""
    first = neighbours_part(found, view, spaces[0], *drawn)
    panels = [(spaces[0], first.with_files(folder))]
    for i, space in enumerate(spaces[1:], start=1):
        own = view if _space_row(found, view, space) is not None else "raw"
        alone = neighbours_part(found, own, space, *drawn)
        if alone.markup and first.markup:
            said = html.escape(SWITCH["alone"].format(table=space, answer=alone.answer))
            files = alone.with_files(folder, f"neighbours_{i}")
            panels.append((space, f'<p class="note">{said}</p>{files}'))
    return first._replace(markup=choice(panels))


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
    paper = html.escape(
        neighbours_text(
            words, view, space, list(rows.groupby("condition")["group"].nunique()), held
        )
    )
    head = "".join(f"<th>{h}</th>" for h in overall.TEXT.alike_heads)
    figure = (
        f'<div class="table-wrap"><table class="alikes"><thead><tr>{head}</tr></thead>'
        f"<tbody>{lines}</tbody></table></div>{more}"
        + legend_box(("", legend), more=legend_text(paper))
    )
    return Neighbours(
        overall.neighbours(words, float(row["share"]), float(row["chance"]), several),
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
    head = "".join(f"<th>{h}</th>" for h in overall.TEXT.neighbours_heads)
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
    said = overall.TEXT.batch
    left = said["own controls, left out"].format(Left=capital(left)) if left else ""
    return said["own controls"] + left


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
