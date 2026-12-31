"""The sets of features of the report (named features, each image model, all of them together)
ordered by how well each separates the conditions: the second tab of "Do the conditions look
different overall?" (private; ``_html_maps``; owner, 30 December 2026). The numbers are
``_method_scores``'s; the first tab, the bars side by side, is ``_html_map_text``'s.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from .._wording import count, listing
from ..plots_overview import Rank, Ranking, ranking_figure
from ._html_choice import choice
from ._html_data import write_csv
from ._html_map_text import Neighbours
from ._html_render import legend_box, legend_line
from ._html_static import legend_text, printed
from ._method_scores import MethodScores
from .answers import overall
from .answers.words import Words

TEXT = overall.TEXT.methods
# Up to this many conditions, each two of them have a dot of their own (15 for 6).
_PAIRS_DRAWN = 6


def with_ranking(
    alike: Neighbours,
    scored: MethodScores | None,
    drawn: tuple[Words, dict[str, str]],
    folder: Path,
) -> Neighbours:
    """``alike`` with its figure in a tab beside the ranking of the sets of features; without
    two sets scored, with the reason below it. ``drawn``: the words and each condition's
    colour; the files in ``folder``."""
    if not alike.markup or scored is None:
        return alike
    if not scored.scores:
        note = TEXT["no ranking"].format(why=_missing(scored) or TEXT["unpairable"])
        return alike._replace(markup=f'{alike.markup}<p class="note">{html.escape(note)}</p>')
    ranking = _ranking(scored, drawn, folder)
    tabs = list(zip(TEXT["tabs"], (alike.markup, ranking), strict=True))
    return alike._replace(markup=choice(tabs, label=TEXT["tabs_label"]))


def _missing(scored: MethodScores) -> str:
    """What the graphs leave out, and why: pairs of conditions, sets of features."""
    said = []
    if scored.unpaired:
        named = listing([TEXT["pair"].format(one=a, other=b) for a, b in scored.unpaired])
        said.append(TEXT["unpaired"].format(pairs=named))
    said += [TEXT["unscored"].format(name=n, why=why) for n, why in scored.unscored.items()]
    return " ".join(said)


def _each(rows: pd.DataFrame, few: bool) -> dict[str, float]:
    """The small dots of a method: each condition, or each two conditions when there are ``few``,
    else each condition by the mean of its pairs."""
    if rows["reference"].eq("").all():
        return {str(c): float(v) for c, v in zip(rows["condition"], rows["score"], strict=True)}
    if few:
        named = zip(rows["condition"], rows["reference"], rows["score"], strict=True)
        return {TEXT["pair"].format(one=a, other=b): float(v) for a, b, v in named}
    turned = rows.rename(columns={"condition": "reference", "reference": "condition"})
    means = pd.concat([rows, turned]).groupby("condition", sort=False)["score"].mean()
    return {str(c): float(v) for c, v in means.items()}


def _rankings(scored: MethodScores) -> list[Ranking]:
    """A graph for each question, then for both: each set of features, the highest first."""
    pairs, few = scored.pairs, _few(scored)
    found = []
    for measure, scores in scored.scores.items():
        own = pairs[pairs["measure"] == measure]
        ranks = [
            Rank(name, score, _each(own[own["method"] == name], few) if len(own) else {})
            for name, score in scores.items()
        ]
        texts = TEXT[measure]
        found.append(Ranking(texts["title"], texts["axis"], ranks, measure == "itself"))
    return found


def _few(scored: MethodScores) -> bool:
    """Whether the conditions are few enough to draw every two of them."""
    return scored.pairs["condition"].nunique() <= _PAIRS_DRAWN


def _ranking(scored: MethodScores, drawn: tuple[Words, dict[str, str]], folder: Path) -> str:
    """The graphs, a row for each set of features, with their legend and files."""
    words, _ = drawn
    rankings = _rankings(scored)
    legend = legend_line('<span class="rank-key"></span>', TEXT["mean"])
    legend += legend_line('<span class="rank-key each"></span>', TEXT["each"])
    few, most = int(scored.pairs["repeats"].min()), int(scored.pairs["repeats"].max())
    repeats = f"{few} to " * (few < most) + count(most, "biological repeat")
    kept = {"k": scored.k, "dots": TEXT["dots, pairs" if _few(scored) else "dots, conditions"]}
    said = [words(TEXT["paper"], repeats=repeats)]
    said += [words(TEXT[measure]["paper"], **kept) for measure in scored.scores]
    said.append(TEXT["no test"])
    paper = " ".join(said) + (TEXT["left out"].format(n=scored.left_out) if scored.left_out else "")
    data = Path(write_csv(scored.pairs, folder, "method_scores.csv")).name
    files = printed(
        {"method_ranking": (ranking_figure(rankings), "")}, folder, [(data, "Data (CSV)")]
    )
    left = _missing(scored)
    alone = f'<p class="note">{html.escape(left)}</p>' if left else ""
    return (
        f'<p class="note">{html.escape(TEXT["ranking"])}</p>'
        f'<div class="ranks">{"".join(map(_graph, rankings))}</div>{alone}{_numbers(rankings)}'
        f"{legend_box(('', legend), more=legend_text(html.escape(paper)))}{files}"
        f'<p class="note">{html.escape(TEXT["read"])}</p>'
    )


def _graph(ranking: Ranking) -> str:
    """One graph: a row for each set of features, on an axis from 0."""
    ticks, said = ranking.ticks, ranking.said

    def at(score: float) -> str:
        place = 100 * (score - ticks[0]) / (ticks[-1] - ticks[0])
        return f"{place:.2f}%"

    def dot(score: float, name: str, kind: str = "") -> str:
        shown = html.escape(f"{said(score)} {name}".strip())
        return f'<i{kind} style="left:{at(score)}" data-said="{shown}"></i>'

    lines = "".join(f'<b style="left:{at(tick)}"></b>' for tick in ticks)
    rows = ""
    for rank in ranking.ranks:
        first, last = rank.span
        each = "".join(dot(score, name) for name, score in rank.each.items())
        mean = dot(rank.score, TEXT["said"] if rank.each else "", ' class="mean"')
        rows += (
            f'<div class="rank-name">{html.escape(rank.name)}</div><div class="rank-track">{lines}'
            f'<span style="left:{at(first)};right:calc(100% - {at(last)})"></span>{each}'
            f"{mean}</div>"
            f'<div class="rank-score">{said(rank.score)}</div>'
        )
    axis = "".join(f'<span style="left:{at(tick)}">{tick:g}</span>' for tick in ticks)
    return (
        f'<div><h5>{html.escape(ranking.title)}</h5><div class="rank">{rows}<div></div>'
        f'<div class="rank-axis">{axis}</div><div></div><div></div>'
        f'<div class="rank-title">{html.escape(ranking.axis)}</div><div></div></div></div>'
    )


def _numbers(rankings: list[Ranking]) -> str:
    """The scores of each comparison for each set of features, folded: a table for each graph,
    a row for each condition or pair, so many conditions make it longer, not wider."""
    tables = ""
    for ranking in (one for one in rankings if one.ranks[0].each):
        ranks = ranking.ranks
        named = (TEXT["head"], *(rank.name for rank in ranks))
        head = "".join(f"<th>{html.escape(name)}</th>" for name in named)
        rows = ""
        for name in ranks[0].each:
            cells = [ranking.said(r.each[name]) if name in r.each else "–" for r in ranks]
            rows += f"<tr><td>{html.escape(name)}</td><td>{'</td><td>'.join(cells)}</td></tr>"
        tables += (
            f"<p>{html.escape(ranking.title)}</p>"
            f'<div class="scroll"><table><tr>{head}</tr>{rows}</table></div>'
        )
    return f"<details><summary>{html.escape(TEXT['numbers'])}</summary>{tables}</details>"


__all__ = ["with_ranking"]
