"""The sets of features of the report (named features, each image model, all of them together)
ordered by how well each separates the conditions: the second tab of "Do the conditions look
different overall?" (private; ``_html_maps``; owner, 30 December 2026). The numbers are
``_method_scores``'s; the first tab, the bars side by side, is ``_html_map_text``'s.
"""

from __future__ import annotations

import html
from pathlib import Path

from .._wording import count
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


def with_ranking(
    alike: Neighbours,
    scored: MethodScores | None,
    drawn: tuple[Words, dict[str, str]],
    folder: Path,
) -> Neighbours:
    """``alike`` with its figure in a tab beside the ranking of the sets of features; as it is
    without two sets scored. ``drawn``: the words and each condition's colour; the files in
    ``folder``."""
    if not alike.markup or scored is None:
        return alike
    ranking = _ranking(scored, drawn, folder)
    tabs = list(zip(TEXT["tabs"], (alike.markup, ranking), strict=True))
    return alike._replace(markup=choice(tabs, label=TEXT["tabs_label"]))


def _rankings(scored: MethodScores) -> list[Ranking]:
    """A graph for each measure: each set of features with its comparisons, the highest first."""
    pairs = scored.pairs.assign(shown=scored.names)
    found = []
    for measure, scores in scored.scores.items():
        own = pairs[pairs["measure"] == measure]
        held = {name: rows.set_index("shown")["score"] for name, rows in own.groupby("method")}
        ranks = [Rank(name, score, held[name].to_dict()) for name, score in scores.items()]
        texts = TEXT[measure]
        found.append(Ranking(texts["title"], texts["axis"], ranks, measure == "neighbour"))
    return found


def _ranking(scored: MethodScores, drawn: tuple[Words, dict[str, str]], folder: Path) -> str:
    """The graphs, a row for each set of features, with their legend and files."""
    words, _ = drawn
    rankings = _rankings(scored)
    legend = legend_line('<span class="rank-key"></span>', TEXT["mean"])
    legend += legend_line('<span class="rank-key each"></span>', TEXT["each"])
    few, most = int(scored.pairs["repeats"].min()), int(scored.pairs["repeats"].max())
    controls = set(scored.pairs["reference"])
    against = TEXT["against"].format(control=controls.pop()) if len(controls) == 1 else ""
    repeats = f"{few} to " * (few < most) + count(most, "biological repeat")
    paper = words(
        TEXT["paper"],
        against=against,
        n=count(len(rankings[0].ranks[0].each), "comparison"),
        repeats=repeats,
    )
    kept = {"against": against, "k": scored.k}
    paper += "".join(" " + words(TEXT[measure]["paper"], **kept) for measure in scored.scores)
    paper += " " + TEXT["no test"]
    paper += TEXT["left out"].format(n=scored.left_out) if scored.left_out else ""
    data = Path(write_csv(scored.pairs, folder, "method_scores.csv")).name
    files = printed(
        {"method_ranking": (ranking_figure(rankings), "")}, folder, [(data, "Data (CSV)")]
    )
    alone = "" if "distance" in scored.scores else f'<p class="note">{TEXT["one repeat"]}</p>'
    return (
        f'<p class="note">{html.escape(TEXT["ranking"].format(against=against))}</p>'
        f'<div class="ranks">{"".join(map(_graph, rankings))}</div>{alone}{_numbers(rankings)}'
        f"{legend_box(('', legend), more=legend_text(html.escape(paper)))}{files}"
        f'<p class="note">{html.escape(TEXT["read"])}</p>'
    )


def _graph(ranking: Ranking) -> str:
    """One graph: a row for each set of features, on an axis from 0."""
    ticks, said = ranking.ticks, ranking.said

    def at(score: float) -> str:
        return f"{100 * (score - ticks[0]) / (ticks[-1] - ticks[0]):.2f}%"

    def dot(score: float, name: str, kind: str = "") -> str:
        shown = html.escape(f"{said(score)} {name}")
        return f'<i{kind} style="left:{at(score)}" data-said="{shown}"></i>'

    lines = "".join(f'<b style="left:{at(tick)}"></b>' for tick in ticks)
    rows = ""
    for rank in ranking.ranks:
        first, last = min(rank.each.values()), max(rank.each.values())
        each = "".join(dot(score, name) for name, score in rank.each.items())
        mean = dot(rank.score, TEXT["said"], ' class="mean"')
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
    """The scores of each comparison for each set of features, folded: a table for each graph."""
    tables = ""
    for ranking in rankings:
        names = list(ranking.ranks[0].each)
        head = "".join(f"<th>{html.escape(name)}</th>" for name in (TEXT["head"], *names))
        rows = ""
        for rank in ranking.ranks:
            cells = [ranking.said(rank.each[n]) if n in rank.each else "–" for n in names]
            rows += f"<tr><td>{html.escape(rank.name)}</td><td>{'</td><td>'.join(cells)}</td></tr>"
        tables += (
            f"<p>{html.escape(ranking.title)}</p>"
            f'<div class="scroll"><table><tr>{head}</tr>{rows}</table></div>'
        )
    return f"<details><summary>{html.escape(TEXT['numbers'])}</summary>{tables}</details>"


__all__ = ["with_ranking"]
